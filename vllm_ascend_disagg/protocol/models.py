# SPDX-License-Identifier: Apache-2.0
"""Extended protocol models for disaggregated serving"""

from enum import Enum
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from pydantic import BaseModel, Field
import time

from vllm.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    CompletionResponse,
)


class RequestStatus(Enum):
    """Request status in disaggregated serving"""
    WAITING = "waiting"                    # Waiting in queue
    PREFILLING = "prefilling"             # Doing prefill
    TRANSFERRING = "transferring"         # KV cache transferring
    DECODING = "decoding"                 # Doing decode
    FINISHED = "finished"                 # Completed
    FAILED = "failed"                     # Failed


class NodeRole(Enum):
    """Node role"""
    PREFILL = "prefill"
    DECODE = "decode"
    HYBRID = "hybrid"


class KVTransferConfigModel(BaseModel):
    """KV Cache transfer configuration model"""
    backend: str = Field(default="auto", description="Transfer backend: hccp/rdma/tcp/auto")
    async_transfer: bool = Field(default=True, description="Enable async transfer")
    priority: int = Field(default=0, description="Transfer priority")


class DisaggChatCompletionRequest(ChatCompletionRequest):
    """Extended chat completion request with disaggregated serving support"""
    
    # Session management
    request_id: Optional[str] = Field(
        default=None,
        description="Client provided request ID for session persistence. "
                   "If provided, server will route same request_id to same node"
    )
    force_new_session: bool = Field(
        default=False,
        description="Force new session, ignore previous context"
    )
    session_timeout: Optional[int] = Field(
        default=3600,
        description="Session timeout in seconds"
    )
    
    # KV transfer configuration
    kv_transfer_config: Optional[KVTransferConfigModel] = Field(
        default=None,
        description="KV Cache transfer configuration"
    )
    
    # Prefill/Decode hint
    prefer_prefill_node: Optional[str] = Field(
        default=None,
        description="Preferred prefill node ID"
    )
    prefer_decode_node: Optional[str] = Field(
        default=None,
        description="Preferred decode node ID"
    )


class DisaggCompletionRequest(CompletionRequest):
    """Extended completion request with disaggregated serving support"""
    
    request_id: Optional[str] = Field(
        default=None,
        description="Client provided request ID for session persistence"
    )
    force_new_session: bool = Field(default=False)
    session_timeout: Optional[int] = Field(default=3600)
    kv_transfer_config: Optional[KVTransferConfigModel] = Field(default=None)


class DisaggChatCompletionResponse(ChatCompletionResponse):
    """Extended chat completion response with disaggregated serving info"""
    
    request_id: str = Field(
        default="",
        description="Server assigned request ID"
    )
    processing_node: Optional[str] = Field(
        default=None,
        description="Current processing node ID"
    )
    node_role: Optional[str] = Field(
        default=None,
        description="Node role: prefill/decode"
    )
    kv_transfer_status: Optional[str] = Field(
        default=None,
        description="KV cache transfer status"
    )
    ttft_ms: Optional[float] = Field(
        default=None,
        description="Time to first token in milliseconds"
    )


class DisaggCompletionResponse(CompletionResponse):
    """Extended completion response with disaggregated serving info"""
    
    request_id: str = Field(default="")
    processing_node: Optional[str] = Field(default=None)
    node_role: Optional[str] = Field(default=None)
    kv_transfer_status: Optional[str] = Field(default=None)
    ttft_ms: Optional[float] = Field(default=None)


@dataclass
class NodeLoadInfo:
    """Node load information"""
    node_id: str
    role: NodeRole
    is_healthy: bool = True
    
    # KV Cache usage (for prefill nodes)
    kv_cache_usage: float = 0.0  # 0.0 ~ 1.0
    kv_cache_used_gb: float = 0.0
    kv_cache_total_gb: float = 0.0
    
    # Queue info
    waiting_requests: int = 0
    running_requests: int = 0
    max_concurrent_reqs: int = 256
    
    # Performance metrics
    avg_ttft_ms: float = 0.0
    avg_tpot_ms: float = 0.0
    
    # NPU utilization
    npu_utilization: float = 0.0
    memory_utilization: float = 0.0
    
    # Timestamp
    last_heartbeat: float = field(default_factory=time.time)
    
    @property
    def load_score(self) -> float:
        """Calculate load score (lower is better)"""
        if not self.is_healthy:
            return float('inf')
        
        # Weighted combination of factors
        score = (
            self.kv_cache_usage * 0.4 +
            (self.running_requests / max(self.max_concurrent_reqs, 1)) * 0.3 +
            (self.waiting_requests / max(self.max_concurrent_reqs, 1)) * 0.2 +
            self.npu_utilization * 0.1
        )
        return score


@dataclass
class SessionInfo:
    """Session information"""
    request_id: str
    current_node_id: str
    node_role: NodeRole
    status: RequestStatus
    
    # Timestamps
    created_at: float = field(default_factory=time.time)
    last_update_time: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + 3600)
    
    # KV Cache info
    kv_cache_location: Optional[str] = None  # Node where KV cache is stored
    kv_cache_size_gb: float = 0.0
    
    # Transfer info
    transfer_start_time: Optional[float] = None
    transfer_end_time: Optional[float] = None
    
    # Context
    prompt_tokens: int = 0
    completion_tokens: int = 0
    
    def is_expired(self) -> bool:
        """Check if session is expired"""
        return time.time() > self.expires_at
    
    def touch(self):
        """Update last access time"""
        self.last_update_time = time.time()


@dataclass
class NodeInfo:
    """Node registration information"""
    node_id: str
    role: NodeRole
    ip: str
    port: int
    npu_devices: List[int] = field(default_factory=list)
    capabilities: Dict[str, Any] = field(default_factory=dict)
    
    # Registration time
    registered_at: float = field(default_factory=time.time)


@dataclass
class KVTransferTask:
    """KV Cache transfer task"""
    task_id: str
    request_id: str
    src_node: str
    dst_node: str
    
    # Transfer status
    status: str = "pending"  # pending / transferring / completed / failed
    
    # Progress
    total_layers: int = 0
    completed_layers: int = 0
    
    # Timing
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    
    # Error info
    error_message: Optional[str] = None
    
    @property
    def progress(self) -> float:
        """Transfer progress (0.0 ~ 1.0)"""
        if self.total_layers == 0:
            return 0.0
        return self.completed_layers / self.total_layers
