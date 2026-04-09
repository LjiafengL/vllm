# SPDX-License-Identifier: Apache-2.0
"""Configuration classes for vLLM Ascend Disaggregated Server"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any
import yaml


class NodeRole(Enum):
    """Node role in disaggregated serving cluster"""
    ROUTER = "router"      # API router only
    PREFILL = "prefill"    # Prefill node only
    DECODE = "decode"      # Decode node only
    HYBRID = "hybrid"      # Both prefill and decode


class KVTransferBackend(Enum):
    """KV Cache transfer backend"""
    HCCP = "hccp"          # Huawei Collective Communication Protocol
    RDMA = "rdma"          # RDMA over RoCE
    TCP = "tcp"            # TCP fallback
    AUTO = "auto"          # Auto select best available


@dataclass
class NodeConfig:
    """Base node configuration"""
    node_id: str
    ip: str
    port: int
    npu_devices: List[int] = field(default_factory=list)
    
    
@dataclass
class PrefillNodeConfig(NodeConfig):
    """Prefill node configuration"""
    max_kv_cache_gb: float = 64.0
    max_batch_size: int = 32
    max_num_batched_tokens: int = 4096
    

@dataclass  
class DecodeNodeConfig(NodeConfig):
    """Decode node configuration"""
    max_concurrent_reqs: int = 256
    max_batch_size: int = 64
    

@dataclass
class KVTransferConfig:
    """KV Cache transfer configuration"""
    backend: KVTransferBackend = KVTransferBackend.HCCP
    async_transfer: bool = True
    priority: int = 0
    
    # HCCP specific
    hccp_group_size: int = 8
    buffer_size_gb: float = 32.0
    
    # RDMA specific
    rdma_device: str = "mlx5_0"
    rdma_gid_index: int = 3
    
    # Quantization
    enable_quantization: bool = True
    quant_bits: int = 8  # 4 or 8


@dataclass
class SessionConfig:
    """Session management configuration"""
    backend: str = "memory"  # memory / redis / etcd
    ttl_seconds: int = 3600
    
    # Redis specific
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None
    
    # etcd specific
    etcd_endpoints: List[str] = field(default_factory=lambda: ["localhost:2379"])


@dataclass
class RoutingConfig:
    """Request routing configuration"""
    strategy: str = "least_kv_usage"  # least_kv_usage / round_robin / weighted / prefix_cache_aware
    health_check_interval: int = 10
    enable_sticky_session: bool = True  # Route same request_id to same node


@dataclass
class DisaggServerConfig:
    """Main server configuration"""
    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    
    # Node role
    node_role: NodeRole = NodeRole.HYBRID
    
    # Node configurations
    prefill_nodes: List[PrefillNodeConfig] = field(default_factory=list)
    decode_nodes: List[DecodeNodeConfig] = field(default_factory=list)
    
    # Sub-configs
    kv_transfer: KVTransferConfig = field(default_factory=KVTransferConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    
    # vLLM engine args (for prefill/decode nodes)
    model: str = ""
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    dtype: str = "auto"
    trust_remote_code: bool = False
    
    @classmethod
    def from_yaml(cls, path: str) -> "DisaggServerConfig":
        """Load configuration from YAML file"""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DisaggServerConfig":
        """Create config from dictionary"""
        # Parse node_role
        node_role = NodeRole(data.get("node_role", "hybrid"))
        
        # Parse prefill nodes
        prefill_nodes = []
        for node_data in data.get("prefill", {}).get("nodes", []):
            prefill_nodes.append(PrefillNodeConfig(
                node_id=node_data["node_id"],
                ip=node_data["ip"],
                port=node_data["port"],
                npu_devices=node_data.get("npu_devices", []),
                max_kv_cache_gb=node_data.get("max_kv_cache_gb", 64.0),
                max_batch_size=node_data.get("max_batch_size", 32),
                max_num_batched_tokens=node_data.get("max_num_batched_tokens", 4096),
            ))
        
        # Parse decode nodes
        decode_nodes = []
        for node_data in data.get("decode", {}).get("nodes", []):
            decode_nodes.append(DecodeNodeConfig(
                node_id=node_data["node_id"],
                ip=node_data["ip"],
                port=node_data["port"],
                npu_devices=node_data.get("npu_devices", []),
                max_concurrent_reqs=node_data.get("max_concurrent_reqs", 256),
                max_batch_size=node_data.get("max_batch_size", 64),
            ))
        
        # Parse KV transfer config
        kv_transfer_data = data.get("kv_transfer", {})
        kv_transfer = KVTransferConfig(
            backend=KVTransferBackend(kv_transfer_data.get("backend", "hccp")),
            async_transfer=kv_transfer_data.get("async_transfer", True),
            priority=kv_transfer_data.get("priority", 0),
            hccp_group_size=kv_transfer_data.get("hccp", {}).get("group_size", 8),
            buffer_size_gb=kv_transfer_data.get("hccp", {}).get("buffer_size_gb", 32.0),
            rdma_device=kv_transfer_data.get("rdma", {}).get("device", "mlx5_0"),
            rdma_gid_index=kv_transfer_data.get("rdma", {}).get("gid_index", 3),
            enable_quantization=kv_transfer_data.get("enable_quantization", True),
            quant_bits=kv_transfer_data.get("quant_bits", 8),
        )
        
        # Parse session config
        session_data = data.get("session", {})
        session = SessionConfig(
            backend=session_data.get("backend", "memory"),
            ttl_seconds=session_data.get("ttl_seconds", 3600),
            redis_host=session_data.get("redis", {}).get("host", "localhost"),
            redis_port=session_data.get("redis", {}).get("port", 6379),
            redis_db=session_data.get("redis", {}).get("db", 0),
            redis_password=session_data.get("redis", {}).get("password"),
            etcd_endpoints=session_data.get("etcd", {}).get("endpoints", ["localhost:2379"]),
        )
        
        # Parse routing config
        routing_data = data.get("routing", {})
        routing = RoutingConfig(
            strategy=routing_data.get("strategy", "least_kv_usage"),
            health_check_interval=routing_data.get("health_check_interval", 10),
            enable_sticky_session=routing_data.get("enable_sticky_session", True),
        )
        
        return cls(
            host=data.get("server", {}).get("host", "0.0.0.0"),
            port=data.get("server", {}).get("port", 8000),
            workers=data.get("server", {}).get("workers", 1),
            node_role=node_role,
            prefill_nodes=prefill_nodes,
            decode_nodes=decode_nodes,
            kv_transfer=kv_transfer,
            session=session,
            routing=routing,
            model=data.get("model", ""),
            tensor_parallel_size=data.get("tensor_parallel_size", 1),
            pipeline_parallel_size=data.get("pipeline_parallel_size", 1),
            dtype=data.get("dtype", "auto"),
            trust_remote_code=data.get("trust_remote_code", False),
        )
    
    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file"""
        data = {
            "server": {
                "host": self.host,
                "port": self.port,
                "workers": self.workers,
            },
            "node_role": self.node_role.value,
            "prefill": {
                "nodes": [
                    {
                        "node_id": n.node_id,
                        "ip": n.ip,
                        "port": n.port,
                        "npu_devices": n.npu_devices,
                        "max_kv_cache_gb": n.max_kv_cache_gb,
                        "max_batch_size": n.max_batch_size,
                        "max_num_batched_tokens": n.max_num_batched_tokens,
                    }
                    for n in self.prefill_nodes
                ]
            },
            "decode": {
                "nodes": [
                    {
                        "node_id": n.node_id,
                        "ip": n.ip,
                        "port": n.port,
                        "npu_devices": n.npu_devices,
                        "max_concurrent_reqs": n.max_concurrent_reqs,
                        "max_batch_size": n.max_batch_size,
                    }
                    for n in self.decode_nodes
                ]
            },
            "kv_transfer": {
                "backend": self.kv_transfer.backend.value,
                "async_transfer": self.kv_transfer.async_transfer,
                "priority": self.kv_transfer.priority,
                "hccp": {
                    "group_size": self.kv_transfer.hccp_group_size,
                    "buffer_size_gb": self.kv_transfer.buffer_size_gb,
                },
                "rdma": {
                    "device": self.kv_transfer.rdma_device,
                    "gid_index": self.kv_transfer.rdma_gid_index,
                },
                "enable_quantization": self.kv_transfer.enable_quantization,
                "quant_bits": self.kv_transfer.quant_bits,
            },
            "session": {
                "backend": self.session.backend,
                "ttl_seconds": self.session.ttl_seconds,
                "redis": {
                    "host": self.session.redis_host,
                    "port": self.session.redis_port,
                    "db": self.session.redis_db,
                    "password": self.session.redis_password,
                },
                "etcd": {
                    "endpoints": self.session.etcd_endpoints,
                },
            },
            "routing": {
                "strategy": self.routing.strategy,
                "health_check_interval": self.routing.health_check_interval,
                "enable_sticky_session": self.routing.enable_sticky_session,
            },
        }
        
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
