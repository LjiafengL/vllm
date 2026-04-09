# SPDX-License-Identifier: Apache-2.0
"""Request router for disaggregated serving"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from vllm_ascend_disagg.config import RoutingConfig
from vllm_ascend_disagg.protocol.models import (
    NodeLoadInfo,
    NodeRole,
    NodeInfo,
    RoutingContext,
)
from vllm_ascend_disagg.router.load_balancer import LoadBalancer, RoutingStrategy

logger = logging.getLogger(__name__)


@dataclass
class RoutingResult:
    """Result of routing decision"""
    prefill_node: Optional[str]
    decode_node: Optional[str]
    is_new_session: bool
    
    # If session exists, this is the current node
    existing_node: Optional[str] = None


class RequestRouter:
    """
    Request router for disaggregated serving cluster.
    
    Maintains node health information and routes requests based on:
    - Session affinity (existing request_id routes to same node)
    - Load balancing (KV cache usage, queue length)
    - User preferences (preferred nodes)
    """
    
    def __init__(self, config: RoutingConfig):
        self.config = config
        self.load_balancer = LoadBalancer(RoutingStrategy(config.strategy))
        
        # Node state
        self._nodes: Dict[str, NodeInfo] = {}  # node_id -> NodeInfo
        self._node_load: Dict[str, NodeLoadInfo] = {}  # node_id -> NodeLoadInfo
        
        # Request routing cache (for sticky sessions)
        self._request_node_cache: Dict[str, str] = {}  # request_id -> node_id
        
        # Health check
        self._health_check_task: Optional[asyncio.Task] = None
        self._running = False
        
    async def start(self):
        """Start request router"""
        self._running = True
        self._health_check_task = asyncio.create_task(self._health_check_loop())
        logger.info("RequestRouter started")
    
    async def stop(self):
        """Stop request router"""
        self._running = False
        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass
        logger.info("RequestRouter stopped")
    
    def register_node(self, node_info: NodeInfo):
        """Register a node to the cluster"""
        self._nodes[node_info.node_id] = node_info
        # Initialize load info
        self._node_load[node_info.node_id] = NodeLoadInfo(
            node_id=node_info.node_id,
            role=node_info.role,
            is_healthy=True,
        )
        logger.info(f"Registered node {node_info.node_id} ({node_info.role.value}) at {node_info.ip}:{node_info.port}")
    
    def unregister_node(self, node_id: str):
        """Unregister a node from the cluster"""
        if node_id in self._nodes:
            del self._nodes[node_id]
        if node_id in self._node_load:
            del self._node_load[node_id]
        # Clean up request cache
        requests_to_remove = [
            req_id for req_id, cached_node in self._request_node_cache.items()
            if cached_node == node_id
        ]
        for req_id in requests_to_remove:
            del self._request_node_cache[req_id]
        logger.info(f"Unregistered node {node_id}")
    
    def update_node_load(self, node_id: str, load_info: NodeLoadInfo):
        """Update node load information"""
        if node_id in self._node_load:
            self._node_load[node_id] = load_info
    
    async def route_request(
        self,
        request_id: str,
        prompt: str,
        prompt_tokens: int,
        is_new: bool,
        prefer_prefill_node: Optional[str] = None,
        prefer_decode_node: Optional[str] = None,
    ) -> RoutingResult:
        """
        Route a request to appropriate nodes.
        
        Args:
            request_id: Request ID
            prompt: Input prompt
            prompt_tokens: Number of prompt tokens
            is_new: Whether this is a new request (no existing session)
            prefer_prefill_node: Preferred prefill node
            prefer_decode_node: Preferred decode node
            
        Returns:
            RoutingResult with prefill/decode node assignments
        """
        context = RoutingContext(
            prompt=prompt,
            prompt_tokens=prompt_tokens,
            request_id=request_id,
            prefer_prefill_node=prefer_prefill_node,
            prefer_decode_node=prefer_decode_node,
        )
        
        # Check sticky session
        if self.config.enable_sticky_session and not is_new:
            if request_id in self._request_node_cache:
                existing_node = self._request_node_cache[request_id]
                if existing_node in self._node_load and self._node_load[existing_node].is_healthy:
                    logger.debug(f"Sticky session: routing {request_id} to existing node {existing_node}")
                    return RoutingResult(
                        prefill_node=None,
                        decode_node=existing_node,
                        is_new_session=False,
                        existing_node=existing_node,
                    )
        
        # New request: route to prefill node
        if is_new:
            prefill_nodes = [
                load for node_id, load in self._node_load.items()
                if load.role == NodeRole.PREFILL and load.is_healthy
            ]
            
            if not prefill_nodes:
                logger.error("No healthy prefill nodes available")
                return RoutingResult(None, None, True)
            
            # Select prefill node
            prefill_node = self.load_balancer.select_prefill_node(prefill_nodes, context)
            
            if not prefill_node:
                return RoutingResult(None, None, True)
            
            # Cache for future sticky routing
            if self.config.enable_sticky_session:
                self._request_node_cache[request_id] = prefill_node
            
            return RoutingResult(
                prefill_node=prefill_node,
                decode_node=None,  # Will be determined after prefill
                is_new_session=True,
            )
        
        # Existing request but node not in cache or unhealthy
        # Route to any healthy decode node
        decode_nodes = [
            load for node_id, load in self._node_load.items()
            if load.role == NodeRole.DECODE and load.is_healthy
        ]
        
        if not decode_nodes:
            logger.error("No healthy decode nodes available")
            return RoutingResult(None, None, False)
        
        decode_node = self.load_balancer.select_decode_node(decode_nodes, context)
        
        if decode_node and self.config.enable_sticky_session:
            self._request_node_cache[request_id] = decode_node
        
        return RoutingResult(
            prefill_node=None,
            decode_node=decode_node,
            is_new_session=False,
        )
    
    async def select_decode_node_for_transfer(
        self,
        request_id: str,
        current_prefill_node: str,
        prefer_decode_node: Optional[str] = None,
    ) -> Optional[str]:
        """
        Select a decode node for KV transfer after prefill.
        
        This should be called after prefill completes and before KV transfer.
        """
        decode_nodes = [
            load for node_id, load in self._node_load.items()
            if load.role == NodeRole.DECODE and load.is_healthy
        ]
        
        if not decode_nodes:
            logger.error("No healthy decode nodes available for transfer")
            return None
        
        context = RoutingContext(
            prompt="",
            prompt_tokens=0,
            request_id=request_id,
            prefer_decode_node=prefer_decode_node,
        )
        
        decode_node = self.load_balancer.select_decode_node(decode_nodes, context)
        
        if decode_node and self.config.enable_sticky_session:
            self._request_node_cache[request_id] = decode_node
        
        return decode_node
    
    def mark_unhealthy(self, node_id: str):
        """Mark a node as unhealthy"""
        if node_id in self._node_load:
            self._node_load[node_id].is_healthy = False
            logger.warning(f"Marked node {node_id} as unhealthy")
    
    def mark_healthy(self, node_id: str):
        """Mark a node as healthy"""
        if node_id in self._node_load:
            self._node_load[node_id].is_healthy = True
            self._node_load[node_id].last_heartbeat = time.time()
            logger.info(f"Marked node {node_id} as healthy")
    
    def get_healthy_nodes(self, role: Optional[NodeRole] = None) -> List[str]:
        """Get list of healthy node IDs"""
        healthy = []
        for node_id, load in self._node_load.items():
            if load.is_healthy:
                if role is None or load.role == role:
                    healthy.append(node_id)
        return healthy
    
    def get_node_info(self, node_id: str) -> Optional[NodeInfo]:
        """Get node information"""
        return self._nodes.get(node_id)
    
    def get_node_load(self, node_id: str) -> Optional[NodeLoadInfo]:
        """Get node load information"""
        return self._node_load.get(node_id)
    
    async def _health_check_loop(self):
        """Background health check loop"""
        while self._running:
            try:
                await asyncio.sleep(self.config.health_check_interval)
                if not self._running:
                    break
                
                await self._check_nodes_health()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in health check loop: {e}")
    
    async def _check_nodes_health(self):
        """Check health of all nodes"""
        now = time.time()
        timeout = self.config.health_check_interval * 3  # 3x interval
        
        for node_id, load in self._node_load.items():
            if now - load.last_heartbeat > timeout:
                if load.is_healthy:
                    logger.warning(f"Node {node_id} heartbeat timeout, marking unhealthy")
                    load.is_healthy = False
    
    async def heartbeat(self, node_id: str, load_info: NodeLoadInfo):
        """Receive heartbeat from a node"""
        if node_id in self._node_load:
            self._node_load[node_id] = load_info
            self._node_load[node_id].last_heartbeat = time.time()
            if not load_info.is_healthy:
                logger.warning(f"Node {node_id} reported unhealthy status")
