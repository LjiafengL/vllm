# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU KV Connector for vLLM Disaggregated Serving"""

import logging
from typing import TYPE_CHECKING, Any, Optional, Dict, List, Tuple
from dataclasses import dataclass

import torch

from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.attention.backends.abstract import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_ascend_disagg.kv_transfer.transfer_engine import AscendTransferEngine, TransferTask
from vllm_ascend_disagg.kv_transfer.quantize import KVCacheQuantizer, DummyQuantizer

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.outputs import KVConnectorOutput

logger = logging.getLogger(__name__)


@dataclass
class AscendConnectorMetadata(KVConnectorMetadata):
    """Metadata for Ascend KV Connector"""
    # Transfer tasks for this step
    transfer_tasks: List[TransferTask] = None
    
    # Block allocation info
    blocks_to_load: Dict[str, List[int]] = None  # layer_name -> block_ids
    blocks_to_save: Dict[str, List[int]] = None  # layer_name -> block_ids
    
    # Source/destination ranks
    src_node_rank: int = 0
    dst_node_rank: int = 0
    
    # Quantization
    use_quantization: bool = False


class AscendKVConnector(KVConnectorBase_V1):
    """
    KV Connector for Ascend NPU disaggregated serving.
    
    Uses HCCP (Huawei Collective Communication Protocol) or RDMA for
    high-performance KV cache transfer between prefill and decode nodes.
    """
    
    prefer_cross_layer_blocks = True
    
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        
        # Transfer configuration
        self._transfer_config = vllm_config.kv_transfer_config
        
        # Initialize transfer engine
        backend = "hccp"  # Default to HCCP for Ascend
        if self._transfer_config and hasattr(self._transfer_config, 'kv_connector'):
            backend = getattr(self._transfer_config, 'kv_connector', 'hccp')
        
        self._transfer_engine = AscendTransferEngine(
            backend=backend,
            buffer_size_gb=32.0,
            enable_quantization=True,
            quant_bits=8,
        )
        
        # Initialize quantizer
        if self._transfer_engine.enable_quantization:
            self._quantizer = KVCacheQuantizer(bits=self._transfer_engine.quant_bits)
        else:
            self._quantizer = DummyQuantizer()
        
        # State for scheduler-side
        self._pending_requests: Dict[str, "Request"] = {}  # request_id -> Request
        self._request_blocks: Dict[str, KVCacheBlocks] = {}  # request_id -> blocks
        self._external_tokens: Dict[str, int] = {}  # request_id -> num_external_tokens
        
        # State for worker-side
        self._kv_caches: Dict[str, torch.Tensor] = {}  # layer_name -> kv_cache
        self._current_metadata: Optional[AscendConnectorMetadata] = None
        
        # Transfer tracking
        self._active_transfers: Dict[str, TransferTask] = {}
        
        logger.info(f"AscendKVConnector initialized: role={role.name}, backend={backend}")
    
    # ==========================================================================
    # Worker-side methods
    # ==========================================================================
    
    def register_kv_caches(self, kv_caches: Dict[str, torch.Tensor]):
        """Register KV caches for transfer"""
        self._kv_caches = kv_caches
        
        # Register with transfer engine
        for layer_name, kv_cache in kv_caches.items():
            self._transfer_engine.register_kv_caches(layer_name, kv_cache)
        
        logger.debug(f"Registered {len(kv_caches)} KV cache layers")
    
    def register_cross_layers_kv_cache(
        self,
        kv_cache: torch.Tensor,
        attn_backend: type["AttentionBackend"]
    ):
        """Register cross-layer KV cache"""
        # Store as single tensor for all layers
        self._cross_layer_cache = kv_cache
        logger.debug("Registered cross-layer KV cache")
    
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        """
        Start loading KV cache from remote.
        Called before forward pass to enable async loading.
        """
        if self.role != KVConnectorRole.WORKER:
            return
        
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, AscendConnectorMetadata):
            return
        
        self._current_metadata = metadata
        
        # Start async receive for each layer
        for layer_name, block_ids in (metadata.blocks_to_load or {}).items():
            if layer_name not in self._kv_caches:
                continue
            
            kv_cache = self._kv_caches[layer_name]
            
            # Start async receive
            task_id = self._transfer_engine.start_recv(
                src_rank=metadata.src_node_rank,
                layer_name=layer_name,
                block_ids=block_ids,
                kv_cache_ptr=kv_cache.data_ptr(),
            )
            
            logger.debug(f"Started KV recv for {layer_name}, blocks={block_ids}")
    
    def wait_for_layer_load(self, layer_name: str) -> None:
        """Wait for KV cache of a specific layer to be loaded"""
        if self._current_metadata is None:
            return
        
        if layer_name not in (self._current_metadata.blocks_to_load or {}):
            return
        
        # Wait for transfer to complete
        self._transfer_engine.wait_for_layer(layer_name, timeout=30.0)
        
        logger.debug(f"KV load complete for {layer_name}")
    
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs
    ) -> None:
        """
        Save KV cache layer to remote.
        Called within attention layer for async saving.
        """
        if self.role != KVConnectorRole.WORKER:
            return
        
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, AscendConnectorMetadata):
            return
        
        if layer_name not in (metadata.blocks_to_save or {}):
            return
        
        block_ids = metadata.blocks_to_save[layer_name]
        
        # Start async send
        task_id = self._transfer_engine.start_send(
            dst_rank=metadata.dst_node_rank,
            layer_name=layer_name,
            block_ids=block_ids,
            kv_cache_ptr=kv_layer.data_ptr(),
        )
        
        logger.debug(f"Started KV send for {layer_name}, blocks={block_ids}")
    
    def wait_for_save(self) -> None:
        """Wait for all KV saves to complete"""
        if self._current_metadata is None:
            return
        
        if not self._current_metadata.blocks_to_save:
            return
        
        self._transfer_engine.wait_for_all(timeout=30.0)
        logger.debug("All KV saves complete")
    
    def get_finished(
        self,
        finished_req_ids: set[str]
    ) -> Tuple[Optional[set[str]], Optional[set[str]]]:
        """Get finished transfer request IDs"""
        # TODO: Track per-request transfer completion
        return None, None
    
    def get_block_ids_with_load_errors(self) -> set[int]:
        """Get block IDs that failed to load"""
        # TODO: Implement error tracking
        return set()
    
    def shutdown(self):
        """Shutdown connector"""
        logger.info("Shutting down AscendKVConnector")
        self._transfer_engine.shutdown()
    
    # ==========================================================================
    # Scheduler-side methods
    # ==========================================================================
    
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> Tuple[Optional[int], bool]:
        """
        Get number of tokens that can be loaded from remote KV cache.
        
        Returns:
            (num_tokens, is_async): Number of tokens that can be loaded,
                                    and whether loading is async.
        """
        if self.role != KVConnectorRole.SCHEDULER:
            return 0, False
        
        request_id = request.request_id
        
        # Check if we have external KV cache available
        # This would query remote decode nodes for available KV cache
        
        # For now, return 0 (no external cache)
        # Full implementation would:
        # 1. Query decode nodes for KV cache availability
        # 2. Calculate token overlap
        # 3. Return number of tokens that can be loaded
        
        return 0, False
    
    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int
    ) -> None:
        """Update connector state after block allocation"""
        if self.role != KVConnectorRole.SCHEDULER:
            return
        
        request_id = request.request_id
        self._request_blocks[request_id] = blocks
        self._external_tokens[request_id] = num_external_tokens
        
        logger.debug(
            f"Updated state for {request_id}: "
            f"blocks={len(blocks.blocks)}, external_tokens={num_external_tokens}"
        )
    
    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """Build connector metadata for this step"""
        if self.role != KVConnectorRole.SCHEDULER:
            return AscendConnectorMetadata()
        
        metadata = AscendConnectorMetadata(
            transfer_tasks=[],
            blocks_to_load={},
            blocks_to_save={},
            use_quantization=self._transfer_engine.enable_quantization,
        )
        
        # Analyze scheduled requests to determine transfers needed
        for new_req in scheduler_output.scheduled_new_reqs:
            request_id = new_req.req_id
            
            # Check if this request needs KV transfer
            if request_id in self._external_tokens:
                external_tokens = self._external_tokens[request_id]
                if external_tokens > 0:
                    # This request needs KV from remote
                    blocks = self._request_blocks.get(request_id)
                    if blocks:
                        block_ids = blocks.get_block_ids()
                        # Add to blocks_to_load for each layer
                        for layer_name in self._kv_caches.keys():
                            if layer_name not in metadata.blocks_to_load:
                                metadata.blocks_to_load[layer_name] = []
                            metadata.blocks_to_load[layer_name].extend(block_ids[0])
        
        return metadata
    
    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        """Update connector state from worker output"""
        # Process output from worker-side connector
        pass
    
    def request_finished(
        self,
        request: "Request",
        block_ids: List[int],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Handle request completion.
        
        Returns:
            (should_delay_free, kv_transfer_params)
        """
        request_id = request.request_id
        
        # Clean up tracking
        if request_id in self._pending_requests:
            del self._pending_requests[request_id]
        if request_id in self._request_blocks:
            del self._request_blocks[request_id]
        if request_id in self._external_tokens:
            del self._external_tokens[request_id]
        
        # If we're in prefill mode, we may want to keep KV cache
        # for transfer to decode node
        
        return False, None  # Don't delay free for now
    
    def take_events(self):
        """Take KV cache events"""
        # Return events for prefix caching coordination
        return []
    
    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: "VllmConfig") -> Optional[str]:
        """Get required KV cache layout"""
        # Ascend prefers NHD layout for some operations
        return None  # Use default
