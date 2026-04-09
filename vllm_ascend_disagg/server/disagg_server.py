# SPDX-License-Identifier: Apache-2.0
"""Main disaggregated server for Ascend NPU"""

import asyncio
import logging
import time
import uuid
from typing import AsyncGenerator, Optional, Dict, Any

from vllm.sampling_params import SamplingParams

from vllm_ascend_disagg.config import (
    DisaggServerConfig,
    NodeRole,
    KVTransferBackend,
)
from vllm_ascend_disagg.protocol.models import (
    DisaggChatCompletionRequest,
    DisaggChatCompletionResponse,
    RequestStatus,
    NodeRole as ProtoNodeRole,
)
from vllm_ascend_disagg.router.request_router import RequestRouter, RoutingResult
from vllm_ascend_disagg.session.session_manager import SessionManager
from vllm_ascend_disagg.server.prefill_engine import PrefillEngineWrapper
from vllm_ascend_disagg.server.decode_engine import DecodeEngineWrapper

logger = logging.getLogger(__name__)


class AscendDisaggregatedServer:
    """
    Ascend NPU Disaggregated Inference Server.
    
    Supports three modes:
    1. ROUTER: API router only, forwards requests to prefill/decode nodes
    2. PREFILL: Prefill-only node
    3. DECODE: Decode-only node
    4. HYBRID: Both prefill and decode (single node for testing)
    """
    
    def __init__(self, config: DisaggServerConfig):
        self.config = config
        self.node_role = config.node_role
        
        # Components
        self.router: Optional[RequestRouter] = None
        self.session_manager: Optional[SessionManager] = None
        
        # Engines
        self.prefill_engines: Dict[str, PrefillEngineWrapper] = {}
        self.decode_engines: Dict[str, DecodeEngineWrapper] = {}
        
        # Local engine (for HYBRID mode)
        self.local_prefill: Optional[PrefillEngineWrapper] = None
        self.local_decode: Optional[DecodeEngineWrapper] = None
        
        # Running state
        self._running = False
        self._heartbeat_task: Optional[asyncio.Task] = None
        
    async def start(self):
        """Start the server"""
        logger.info(f"Starting AscendDisaggregatedServer in {self.node_role.value} mode")
        self._running = True
        
        if self.node_role == NodeRole.ROUTER:
            await self._start_router_mode()
        elif self.node_role == NodeRole.PREFILL:
            await self._start_prefill_mode()
        elif self.node_role == NodeRole.DECODE:
            await self._start_decode_mode()
        elif self.node_role == NodeRole.HYBRID:
            await self._start_hybrid_mode()
        
        logger.info("AscendDisaggregatedServer started")
    
    async def stop(self):
        """Stop the server"""
        logger.info("Stopping AscendDisaggregatedServer")
        self._running = False
        
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        
        # Stop engines
        for engine in self.prefill_engines.values():
            await engine.stop()
        for engine in self.decode_engines.values():
            await engine.stop()
        
        if self.local_prefill:
            await self.local_prefill.stop()
        if self.local_decode:
            await self.local_decode.stop()
        
        # Stop components
        if self.session_manager:
            await self.session_manager.stop()
        if self.router:
            await self.router.stop()
        
        logger.info("AscendDisaggregatedServer stopped")
    
    async def _start_router_mode(self):
        """Start as router-only node"""
        # Initialize router
        self.router = RequestRouter(self.config.routing)
        await self.router.start()
        
        # Initialize session manager
        self.session_manager = SessionManager(self.config.session)
        await self.session_manager.start()
        
        # Register prefill nodes
        for node_config in self.config.prefill_nodes:
            from vllm_ascend_disagg.protocol.models import NodeInfo
            node_info = NodeInfo(
                node_id=node_config.node_id,
                role=ProtoNodeRole.PREFILL,
                ip=node_config.ip,
                port=node_config.port,
                npu_devices=node_config.npu_devices,
            )
            self.router.register_node(node_info)
        
        # Register decode nodes
        for node_config in self.config.decode_nodes:
            from vllm_ascend_disagg.protocol.models import NodeInfo
            node_info = NodeInfo(
                node_id=node_config.node_id,
                role=ProtoNodeRole.DECODE,
                ip=node_config.ip,
                port=node_config.port,
                npu_devices=node_config.npu_devices,
            )
            self.router.register_node(node_info)
        
        logger.info(f"Router mode: registered {len(self.config.prefill_nodes)} prefill nodes, "
                   f"{len(self.config.decode_nodes)} decode nodes")
    
    async def _start_prefill_mode(self):
        """Start as prefill-only node"""
        # Create local prefill engine
        # For now, use first prefill node config
        if not self.config.prefill_nodes:
            raise ValueError("No prefill node configuration")
        
        node_config = self.config.prefill_nodes[0]
        self.local_prefill = PrefillEngineWrapper(
            node_config=node_config,
            model=self.config.model,
            tensor_parallel_size=self.config.tensor_parallel_size,
            pipeline_parallel_size=self.config.pipeline_parallel_size,
            dtype=self.config.dtype,
            trust_remote_code=self.config.trust_remote_code,
        )
        await self.local_prefill.start()
        
        # Start heartbeat
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
    
    async def _start_decode_mode(self):
        """Start as decode-only node"""
        if not self.config.decode_nodes:
            raise ValueError("No decode node configuration")
        
        node_config = self.config.decode_nodes[0]
        self.local_decode = DecodeEngineWrapper(
            node_config=node_config,
            model=self.config.model,
            tensor_parallel_size=self.config.tensor_parallel_size,
            pipeline_parallel_size=self.config.pipeline_parallel_size,
            dtype=self.config.dtype,
            trust_remote_code=self.config.trust_remote_code,
        )
        await self.local_decode.start()
        
        # Start heartbeat
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
    
    async def _start_hybrid_mode(self):
        """Start as hybrid node (both prefill and decode)"""
        # Create both engines for local testing
        if self.config.prefill_nodes:
            prefill_config = self.config.prefill_nodes[0]
            self.local_prefill = PrefillEngineWrapper(
                node_config=prefill_config,
                model=self.config.model,
                tensor_parallel_size=self.config.tensor_parallel_size,
                dtype=self.config.dtype,
            )
            await self.local_prefill.start()
        
        if self.config.decode_nodes:
            decode_config = self.config.decode_nodes[0]
            self.local_decode = DecodeEngineWrapper(
                node_config=decode_config,
                model=self.config.model,
                tensor_parallel_size=self.config.tensor_parallel_size,
                dtype=self.config.dtype,
            )
            await self.local_decode.start()
    
    async def generate(
        self,
        request: DisaggChatCompletionRequest,
    ) -> AsyncGenerator[DisaggChatCompletionResponse, None]:
        """
        Main generation entry point.
        
        Handles:
        1. Session management (new vs existing)
        2. Routing to appropriate nodes
        3. Prefill phase (if new)
        4. KV cache transfer (if needed)
        5. Decode phase
        """
        # Generate request ID if not provided
        request_id = request.request_id or str(uuid.uuid4())
        
        # Check session
        session = None
        if self.session_manager:
            session = await self.session_manager.get_session(request_id)
        
        is_new = session is None or request.force_new_session
        
        if self.node_role == NodeRole.ROUTER:
            # Router mode: forward to appropriate nodes
            async for response in self._handle_router_mode(
                request_id, request, is_new
            ):
                yield response
        elif self.node_role == NodeRole.HYBRID:
            # Hybrid mode: local processing
            async for response in self._handle_hybrid_mode(
                request_id, request, is_new
            ):
                yield response
        else:
            # Prefill or Decode mode: process locally
            if self.node_role == NodeRole.PREFILL:
                async for response in self._handle_prefill_mode(
                    request_id, request
                ):
                    yield response
            else:  # DECODE
                async for response in self._handle_decode_mode(
                    request_id, request, session
                ):
                    yield response
    
    async def _handle_router_mode(
        self,
        request_id: str,
        request: DisaggChatCompletionRequest,
        is_new: bool,
    ) -> AsyncGenerator[DisaggChatCompletionResponse, None]:
        """Handle request in router mode"""
        # Route request
        routing = await self.router.route_request(
            request_id=request_id,
            prompt=str(request.messages),
            prompt_tokens=0,  # Would be computed
            is_new=is_new,
            prefer_prefill_node=request.prefer_prefill_node,
            prefer_decode_node=request.prefer_decode_node,
        )
        
        if routing.prefill_node:
            # New request: route to prefill
            await self.session_manager.create_session(
                request_id=request_id,
                node_id=routing.prefill_node,
                node_role=ProtoNodeRole.PREFILL,
            )
            
            # Forward to prefill node (would use RPC/HTTP)
            # Placeholder: yield mock response
            yield DisaggChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=request.model,
                choices=[],
                processing_node=routing.prefill_node,
                node_role="prefill",
            )
            
        elif routing.decode_node:
            # Existing request: route to decode
            await self.session_manager.update_session(
                request_id=request_id,
                node_id=routing.decode_node,
            )
            
            # Forward to decode node
            yield DisaggChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=request.model,
                choices=[],
                processing_node=routing.decode_node,
                node_role="decode",
            )
    
    async def _handle_hybrid_mode(
        self,
        request_id: str,
        request: DisaggChatCompletionRequest,
        is_new: bool,
    ) -> AsyncGenerator[DisaggChatCompletionResponse, None]:
        """Handle request in hybrid mode (local prefill + decode)"""
        sampling_params = SamplingParams(
            temperature=request.temperature or 0.7,
            max_tokens=request.max_tokens or 256,
        )
        
        if is_new and self.local_prefill:
            # Create session
            if self.session_manager:
                await self.session_manager.create_session(
                    request_id=request_id,
                    node_id="local_prefill",
                    node_role=ProtoNodeRole.PREFILL,
                )
            
            # Run prefill
            prefill_start = time.time()
            async for output in self.local_prefill.prefill(
                request_id=request_id,
                prompt=str(request.messages),
                sampling_params=sampling_params,
            ):
                # First token generated
                ttft = (time.time() - prefill_start) * 1000
                
                # In real implementation, transfer KV cache
                if self.local_decode:
                    kv_metadata = await self.local_prefill.prepare_kv_transfer(
                        request_id, "local_decode"
                    )
                    await self.local_decode.load_kv_cache(request_id, kv_metadata)
                
                yield DisaggChatCompletionResponse(
                    id=request_id,
                    object="chat.completion.chunk",
                    created=int(time.time()),
                    model=request.model,
                    choices=[],
                    processing_node="local",
                    node_role="prefill",
                    ttft_ms=ttft,
                )
                break
        
        # Run decode
        if self.local_decode:
            if self.session_manager:
                await self.session_manager.mark_decode_start(request_id)
            
            async for output in self.local_decode.decode(
                request_id=request_id,
                prompt=str(request.messages),
                sampling_params=sampling_params,
            ):
                # Yield decoded tokens
                yield DisaggChatCompletionResponse(
                    id=request_id,
                    object="chat.completion.chunk",
                    created=int(time.time()),
                    model=request.model,
                    choices=[],  # Would be populated from output
                    processing_node="local",
                    node_role="decode",
                )
    
    async def _handle_prefill_mode(
        self,
        request_id: str,
        request: DisaggChatCompletionRequest,
    ) -> AsyncGenerator[DisaggChatCompletionResponse, None]:
        """Handle request in prefill mode"""
        if not self.local_prefill:
            raise RuntimeError("Prefill engine not available")
        
        sampling_params = SamplingParams(
            temperature=request.temperature or 0.7,
            max_tokens=request.max_tokens or 256,
        )
        
        async for output in self.local_prefill.prefill(
            request_id=request_id,
            prompt=str(request.messages),
            sampling_params=sampling_params,
        ):
            yield DisaggChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=request.model,
                choices=[],
                processing_node=self.config.prefill_nodes[0].node_id if self.config.prefill_nodes else "unknown",
                node_role="prefill",
            )
    
    async def _handle_decode_mode(
        self,
        request_id: str,
        request: DisaggChatCompletionRequest,
        session: Any,
    ) -> AsyncGenerator[DisaggChatCompletionResponse, None]:
        """Handle request in decode mode"""
        if not self.local_decode:
            raise RuntimeError("Decode engine not available")
        
        sampling_params = SamplingParams(
            temperature=request.temperature or 0.7,
            max_tokens=request.max_tokens or 256,
        )
        
        if session is None:
            # Need to load KV cache first
            # This would be triggered by router
            logger.warning(f"No session found for {request_id}, may need KV cache load")
        
        async for output in self.local_decode.decode(
            request_id=request_id,
            prompt=str(request.messages),
            sampling_params=sampling_params,
        ):
            yield DisaggChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=request.model,
                choices=[],
                processing_node=self.config.decode_nodes[0].node_id if self.config.decode_nodes else "unknown",
                node_role="decode",
            )
    
    async def _heartbeat_loop(self):
        """Send periodic heartbeats"""
        while self._running:
            try:
                await asyncio.sleep(10)
                if not self._running:
                    break
                
                # Send load info to router if configured
                # This would be an RPC call to the router
                pass
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Heartbeat error: {e}")
