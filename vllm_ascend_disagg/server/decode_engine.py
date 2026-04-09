# SPDX-License-Identifier: Apache-2.0
"""Decode engine wrapper for Ascend disaggregated serving"""

import asyncio
import logging
from typing import AsyncGenerator, Optional, Dict, Any

from vllm import AsyncLLM
from vllm.config import VllmConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import SamplingParams

from vllm_ascend_disagg.config import DecodeNodeConfig
from vllm_ascend_disagg.protocol.models import NodeLoadInfo, NodeRole

logger = logging.getLogger(__name__)


class DecodeEngineWrapper:
    """
    Wrapper for vLLM AsyncLLM configured for decode-only mode.
    
    Key differences from standard vLLM:
    - Accepts pre-computed KV cache from prefill nodes
    - Optimized for memory-bandwidth-bound decode operations
    - May use different batching strategy (smaller batches, more frequent)
    """
    
    def __init__(
        self,
        node_config: DecodeNodeConfig,
        model: str,
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        dtype: str = "auto",
        trust_remote_code: bool = False,
    ):
        self.node_config = node_config
        self.model = model
        self.tensor_parallel_size = tensor_parallel_size
        
        # Create engine args optimized for decode
        self.engine_args = AsyncEngineArgs(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            # Decode-optimized settings
            max_num_seqs=node_config.max_batch_size,
            max_num_batched_tokens=node_config.max_batch_size * 2,  # Small for decode
            # Disable chunked prefill (not needed for decode)
            enable_chunked_prefill=False,
            # Use V1 architecture
            use_v2=True,
        )
        
        self.engine: Optional[AsyncLLM] = None
        self._running = False
        
        # Track loaded KV cache for sessions
        self._loaded_sessions: Dict[str, Dict[str, Any]] = {}
    
    async def start(self):
        """Start decode engine"""
        logger.info(f"Starting DecodeEngine on {self.node_config.node_id}")
        
        # Create vLLM engine
        vllm_config = self.engine_args.create_engine_config()
        
        self.engine = AsyncLLM.from_vllm_config(
            vllm_config=vllm_config,
            start_engine_loop=True,
        )
        
        self._running = True
        logger.info(f"DecodeEngine {self.node_config.node_id} started")
    
    async def stop(self):
        """Stop decode engine"""
        self._running = False
        if self.engine:
            self.engine.shutdown()
            self.engine = None
        logger.info(f"DecodeEngine {self.node_config.node_id} stopped")
    
    async def load_kv_cache(
        self,
        request_id: str,
        kv_transfer_metadata: Dict[str, Any],
    ) -> bool:
        """
        Load KV cache from prefill node.
        
        This is called before starting decode for a new session.
        
        Args:
            request_id: Request ID
            kv_transfer_metadata: Metadata from prefill node
            
        Returns:
            True if KV cache loaded successfully
        """
        logger.info(f"Loading KV cache for {request_id} from {kv_transfer_metadata.get('src_node')}")
        
        # This would:
        # 1. Coordinate with KV Transfer Engine
        # 2. Allocate KV cache blocks
        # 3. Receive KV data from prefill node
        # 4. Populate local KV cache
        
        # Placeholder: simulate transfer
        await asyncio.sleep(0.001)
        
        self._loaded_sessions[request_id] = {
            "metadata": kv_transfer_metadata,
            "loaded_at": asyncio.get_event_loop().time(),
        }
        
        return True
    
    async def decode(
        self,
        request_id: str,
        prompt: str,
        sampling_params: SamplingParams,
    ) -> AsyncGenerator[Any, None]:
        """
        Execute decode phase for a request.
        
        This assumes KV cache has already been loaded via load_kv_cache.
        """
        if not self.engine:
            raise RuntimeError("Engine not started")
        
        # Check if we have KV cache for this session
        if request_id not in self._loaded_sessions:
            logger.warning(f"No KV cache found for {request_id}, may need to load first")
        
        logger.debug(f"Starting decode for {request_id}")
        
        # Generate with vLLM
        async for output in self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        ):
            yield output
    
    async def continue_generation(
        self,
        request_id: str,
        sampling_params: SamplingParams,
    ) -> AsyncGenerator[Any, None]:
        """
        Continue generation for an existing session.
        
        This is used for multi-turn conversations where the decode
        node already has the KV cache.
        """
        if not self.engine:
            raise RuntimeError("Engine not started")
        
        if request_id not in self._loaded_sessions:
            raise ValueError(f"Session {request_id} not found")
        
        # Continue generation
        # In vLLM, this would be handled by the existing request
        # For simplicity, we generate with empty prompt to continue
        async for output in self.engine.generate(
            prompt="",  # Continue from existing context
            sampling_params=sampling_params,
            request_id=request_id,
        ):
            yield output
    
    async def release_session(self, request_id: str) -> bool:
        """Release KV cache for a session"""
        if request_id in self._loaded_sessions:
            del self._loaded_sessions[request_id]
            
            # Abort request in engine
            if self.engine:
                await self.engine.abort(request_id)
            
            return True
        return False
    
    async def get_load_info(self) -> NodeLoadInfo:
        """Get current load information for this node"""
        if not self.engine:
            return NodeLoadInfo(
                node_id=self.node_config.node_id,
                role=NodeRole.DECODE,
                is_healthy=False,
            )
        
        # Get engine stats
        num_sessions = len(self._loaded_sessions)
        
        # Placeholder implementation
        return NodeLoadInfo(
            node_id=self.node_config.node_id,
            role=NodeRole.DECODE,
            is_healthy=True,
            waiting_requests=0,
            running_requests=num_sessions,
            max_concurrent_reqs=self.node_config.max_concurrent_reqs,
        )
    
    async def health_check(self) -> bool:
        """Check if engine is healthy"""
        if not self.engine:
            return False
        try:
            await self.engine.check_health()
            return True
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
