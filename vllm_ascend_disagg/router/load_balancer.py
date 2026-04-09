# SPDX-License-Identifier: Apache-2.0
"""Load balancing strategies for disaggregated serving"""

import random
import logging
from enum import Enum
from typing import List, Optional, Dict
from dataclasses import dataclass

from vllm_ascend_disagg.protocol.models import NodeLoadInfo, NodeRole

logger = logging.getLogger(__name__)


class RoutingStrategy(Enum):
    """Routing strategies"""
    LEAST_KV_USAGE = "least_kv_usage"           # Select node with lowest KV cache usage
    ROUND_ROBIN = "round_robin"                 # Simple round-robin
    WEIGHTED = "weighted"                       # Weighted by NPU capability
    PREFIX_CACHE_AWARE = "prefix_cache_aware"   # Maximize prefix cache hit
    LEAST_LOAD = "least_load"                   # Select node with lowest load score


@dataclass
class RoutingContext:
    """Context for routing decision"""
    prompt: str
    prompt_tokens: int
    request_id: str
    prefer_prefill_node: Optional[str] = None
    prefer_decode_node: Optional[str] = None


class LoadBalancer:
    """Load balancer for prefill/decode nodes"""
    
    def __init__(self, strategy: RoutingStrategy = RoutingStrategy.LEAST_KV_USAGE):
        self.strategy = strategy
        self._round_robin_index = 0
        self._node_weights: Dict[str, float] = {}
        
    def select_prefill_node(
        self,
        nodes: List[NodeLoadInfo],
        context: RoutingContext
    ) -> Optional[str]:
        """Select a prefill node for new request"""
        healthy_nodes = [n for n in nodes if n.is_healthy and n.role == NodeRole.PREFILL]
        
        if not healthy_nodes:
            logger.warning("No healthy prefill nodes available")
            return None
        
        # Check preferred node
        if context.prefer_prefill_node:
            for node in healthy_nodes:
                if node.node_id == context.prefer_prefill_node:
                    return node.node_id
        
        if self.strategy == RoutingStrategy.LEAST_KV_USAGE:
            return self._select_by_least_kv_usage(healthy_nodes)
        elif self.strategy == RoutingStrategy.ROUND_ROBIN:
            return self._select_by_round_robin(healthy_nodes)
        elif self.strategy == RoutingStrategy.WEIGHTED:
            return self._select_by_weighted(healthy_nodes)
        elif self.strategy == RoutingStrategy.LEAST_LOAD:
            return self._select_by_least_load(healthy_nodes)
        else:
            return self._select_by_least_kv_usage(healthy_nodes)
    
    def select_decode_node(
        self,
        nodes: List[NodeLoadInfo],
        context: RoutingContext
    ) -> Optional[str]:
        """Select a decode node for KV transfer"""
        healthy_nodes = [n for n in nodes if n.is_healthy and n.role == NodeRole.DECODE]
        
        if not healthy_nodes:
            logger.warning("No healthy decode nodes available")
            return None
        
        # Check preferred node
        if context.prefer_decode_node:
            for node in healthy_nodes:
                if node.node_id == context.prefer_decode_node:
                    return node.node_id
        
        # For decode, we care more about queue length and NPU utilization
        return self._select_by_least_load(healthy_nodes)
    
    def _select_by_least_kv_usage(self, nodes: List[NodeLoadInfo]) -> str:
        """Select node with lowest KV cache usage"""
        selected = min(nodes, key=lambda n: n.kv_cache_usage)
        logger.debug(f"Selected {selected.node_id} by least KV usage ({selected.kv_cache_usage:.2f})")
        return selected.node_id
    
    def _select_by_round_robin(self, nodes: List[NodeLoadInfo]) -> str:
        """Select node by round-robin"""
        idx = self._round_robin_index % len(nodes)
        self._round_robin_index += 1
        selected = nodes[idx]
        logger.debug(f"Selected {selected.node_id} by round-robin (index {idx})")
        return selected.node_id
    
    def _select_by_weighted(self, nodes: List[NodeLoadInfo]) -> str:
        """Select node by weighted random"""
        # Calculate weights based on remaining capacity
        weights = []
        for node in nodes:
            # Weight = inverse of load score
            weight = max(0.01, 1.0 - node.load_score)
            weights.append(weight)
        
        # Weighted random selection
        total = sum(weights)
        r = random.uniform(0, total)
        cumsum = 0
        for node, weight in zip(nodes, weights):
            cumsum += weight
            if r <= cumsum:
                logger.debug(f"Selected {node.node_id} by weighted random (weight {weight:.2f})")
                return node.node_id
        
        return nodes[-1].node_id
    
    def _select_by_least_load(self, nodes: List[NodeLoadInfo]) -> str:
        """Select node with lowest overall load score"""
        selected = min(nodes, key=lambda n: n.load_score)
        logger.debug(f"Selected {selected.node_id} by least load ({selected.load_score:.2f})")
        return selected.node_id
    
    def update_node_weights(self, weights: Dict[str, float]):
        """Update node weights for weighted routing"""
        self._node_weights = weights


class PrefixCacheAwareRouter:
    """Router that considers prefix cache hits"""
    
    def __init__(self):
        # Track which nodes have which prefixes
        self._prefix_index: Dict[str, List[str]] = {}  # prefix_hash -> [node_ids]
        
    def register_prefix(self, prefix_hash: str, node_id: str):
        """Register that a node has a prefix cached"""
        if prefix_hash not in self._prefix_index:
            self._prefix_index[prefix_hash] = []
        if node_id not in self._prefix_index[prefix_hash]:
            self._prefix_index[prefix_hash].append(node_id)
    
    def find_nodes_with_prefix(self, prefix_hash: str) -> List[str]:
        """Find nodes that have a specific prefix cached"""
        return self._prefix_index.get(prefix_hash, [])
    
    def select_node_with_prefix(
        self,
        prompt: str,
        nodes: List[NodeLoadInfo]
    ) -> Optional[str]:
        """
        Select node that has the most prefix overlap with prompt.
        This is a simplified version - full implementation would use
        vLLM's prefix caching mechanism.
        """
        # TODO: Integrate with vLLM's actual prefix caching
        # For now, fall back to least KV usage
        if not nodes:
            return None
        return min(nodes, key=lambda n: n.kv_cache_usage).node_id
