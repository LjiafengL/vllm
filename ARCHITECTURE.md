# vLLM Ascend Disaggregated Serving Architecture

## Overview

This document describes the architecture of the disaggregated inference system for Huawei Ascend NPU, inspired by NVIDIA Dynamo.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              API Server (Router)                             │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────────────┐  │
│  │  Request Router │  │ Session Manager │  │    Request ID → Node Map    │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                  ▼
        ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
        │  Prefill Node 1  │ │  Prefill Node 2  │ │  Prefill Node N  │
        │  (Ascend NPU)    │ │  (Ascend NPU)    │ │  (Ascend NPU)    │
        └──────────────────┘ └──────────────────┘ └──────────────────┘
                    │                  │                  │
                    └──────────────────┼──────────────────┘
                                       ▼
                           ┌─────────────────────┐
                           │   KV Transfer Bus   │
                           │ (Ascend HCCP/RDMA)  │
                           └─────────────────────┘
                                       │
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                  ▼
        ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
        │  Decode Node 1   │ │  Decode Node 2   │ │  Decode Node N   │
        │  (Ascend NPU)    │ │  (Ascend NPU)    │ │  (Ascend NPU)    │
        └──────────────────┘ └──────────────────┘ └──────────────────┘
```

## Core Components

### 1. Request Router (`router/`)

**Purpose**: Route incoming requests to appropriate prefill or decode nodes.

**Key Classes**:
- `RequestRouter`: Main routing logic
- `LoadBalancer`: Load balancing strategies

**Routing Logic**:
1. Check if `request_id` exists in session cache
2. If existing: Route to the same decode node (sticky session)
3. If new: Route to least-loaded prefill node
4. After prefill: Route to selected decode node for KV transfer

**Strategies**:
- `LEAST_KV_USAGE`: Select prefill node with lowest KV cache usage
- `LEAST_LOAD`: Select node with lowest overall load
- `ROUND_ROBIN`: Simple round-robin distribution
- `PREFIX_CACHE_AWARE`: Route to node with best prefix cache match

### 2. Session Manager (`session/`)

**Purpose**: Manage request sessions and persist request_id → node mappings.

**Key Classes**:
- `SessionManager`: Main session management interface
- `SessionStorage`: Abstract storage backend
- `MemorySessionStorage`: In-memory storage (development)
- `RedisSessionStorage`: Redis-backed storage (production)
- `EtcdSessionStorage`: etcd-backed storage (high availability)

**Session Lifecycle**:
```
NEW ──▶ PREFILLING ──▶ TRANSFERRING ──▶ DECODING ──▶ FINISHED
         │                                    │
         └───────▶ FAILED ◀───────────────────┘
```

**Session State**:
- `request_id`: Unique identifier
- `current_node_id`: Node currently processing the request
- `kv_cache_location`: Node where KV cache is stored
- `status`: Current status in lifecycle
- `expires_at`: TTL for session cleanup

### 3. KV Transfer Engine (`kv_transfer/`)

**Purpose**: High-performance KV cache transfer between prefill and decode nodes.

**Key Classes**:
- `AscendTransferEngine`: Transfer engine using HCCP/RDMA/TCP
- `AscendKVConnector`: vLLM KV Connector V1 implementation
- `KVCacheQuantizer`: 4-bit/8-bit quantization

**Transfer Flow**:
```
1. Prefill completes, KV cache in GPU memory
2. Quantize KV cache (optional, 8-bit recommended)
3. Initiate async transfer via HCCP
4. Decode node receives and stores in local KV cache
5. Decode begins generation
```

**Transfer Backends**:
- **HCCP** (Huawei Collective Communication Protocol): Best performance on Ascend
- **RDMA**: Zero-copy transfer over RoCE
- **TCP**: Fallback for compatibility

**Quantization**:
- Per-channel quantization for better accuracy
- 8-bit: ~2x bandwidth reduction, minimal accuracy loss
- 4-bit: ~4x bandwidth reduction, some accuracy loss

### 4. Prefill Engine (`server/prefill_engine.py`)

**Purpose**: Handle compute-bound prefill phase.

**Optimizations**:
- Larger batch sizes for throughput
- Chunked prefill for long contexts
- Prefix caching for common prompts

**Output**:
- First token
- KV cache metadata for transfer
- Transfer descriptors

### 5. Decode Engine (`server/decode_engine.py`)

**Purpose**: Handle memory-bandwidth-bound decode phase.

**Optimizations**:
- Smaller batches for latency
- Continuous batching
- Speculative decoding (if enabled)

**Input**:
- KV cache from prefill node
- Generation parameters

### 6. Disaggregated Server (`server/disagg_server.py`)

**Purpose**: Main orchestrator integrating all components.

**Operating Modes**:
1. **ROUTER**: API gateway only, forwards to worker nodes
2. **PREFILL**: Prefill-only worker
3. **DECODE**: Decode-only worker
4. **HYBRID**: Both prefill and decode (single-node testing)

## Data Flow

### New Request Flow

```
1. Client sends request with request_id (or server generates one)
2. Router checks session cache (miss for new request)
3. Router selects prefill node via load balancer
4. Session created with status=PREFILLING
5. Request forwarded to prefill node
6. Prefill node processes prompt, generates first token
7. Prefill node prepares KV cache for transfer
8. Router selects decode node
9. KV cache transferred via HCCP
10. Session updated with decode node, status=DECODING
11. Decode node generates remaining tokens
12. Session marked FINISHED
```

### Continuation Flow (Same Session)

```
1. Client sends request with same request_id
2. Router checks session cache (hit)
3. Request routed to same decode node
4. Decode node continues from existing KV cache
5. New tokens generated and returned
```

## API Extensions

### Request Extensions

```json
{
  "model": "meta-llama/Llama-2-7b-hf",
  "messages": [...],
  "request_id": "uuid-for-session",  // NEW: Session identifier
  "force_new_session": false,        // NEW: Force new session
  "session_timeout": 3600,           // NEW: Session TTL
  "kv_transfer_config": {            // NEW: Transfer config
    "backend": "hccp",
    "async_transfer": true
  }
}
```

### Response Extensions

```json
{
  "id": "response-id",
  "choices": [...],
  "request_id": "uuid-for-session",  // Echo back
  "processing_node": "prefill-1",    // Current node
  "node_role": "prefill",            // prefill/decode
  "kv_transfer_status": "completed", // If applicable
  "ttft_ms": 150.0                   // Time to first token
}
```

## Configuration

### Key Parameters

**Prefill Node**:
- `max_kv_cache_gb`: Maximum KV cache size
- `max_batch_size`: Max concurrent prefill requests
- `max_num_batched_tokens`: Max tokens per batch

**Decode Node**:
- `max_concurrent_reqs`: Max concurrent decode requests
- `max_batch_size`: Max sequences per batch

**KV Transfer**:
- `backend`: HCCP/RDMA/TCP
- `enable_quantization`: Enable KV cache compression
- `quant_bits`: 4 or 8

### Example Deployment

**Small Cluster (4 nodes)**:
- 1 Router node (CPU only)
- 1 Prefill node (4 NPUs)
- 2 Decode nodes (4 NPUs each)

**Large Cluster (16 nodes)**:
- 2 Router nodes (with load balancer)
- 4 Prefill nodes (8 NPUs each)
- 10 Decode nodes (8 NPUs each)
- Redis cluster for session storage

## Performance Considerations

### Prefill Node Tuning

1. **Batch Size**: Larger batches better utilize compute
2. **Chunked Prefill**: Essential for long contexts (>4K tokens)
3. **Prefix Caching**: Enable for repeated prompts

### Decode Node Tuning

1. **Concurrent Requests**: Balance throughput vs latency
2. **Batching Strategy**: Continuous batching for efficiency
3. **KV Cache Management**: Eviction policy for memory pressure

### KV Transfer Tuning

1. **Quantization**: 8-bit recommended (good trade-off)
2. **Async Transfer**: Overlap with computation when possible
3. **Buffer Size**: Large enough for biggest model layer

### Network Considerations

1. **HCCP**: Best for intra-node communication
2. **RDMA**: Required for inter-node with low latency
3. **TCP**: Use only if RDMA unavailable (higher latency)

## Failure Handling

### Prefill Node Failure

1. Detect via health check timeout
2. Mark node unhealthy
3. Retry request on another prefill node
4. Clean up partial sessions

### Decode Node Failure

1. Detect via health check timeout
2. Mark node unhealthy
3. For existing sessions: may need to restart from prefill
4. For new sessions: route to healthy decode node

### KV Transfer Failure

1. Retry transfer (with exponential backoff)
2. If retries exhausted: fallback to recompute
3. Log for analysis

## Monitoring

### Key Metrics

**Router**:
- Request latency (p50, p95, p99)
- Routing decisions per second
- Cache hit rate (sticky sessions)

**Prefill Nodes**:
- KV cache utilization
- Prefill throughput (tokens/sec)
- Queue length

**Decode Nodes**:
- Active sessions
- Decode throughput (tokens/sec)
- ITL (inter-token latency)

**KV Transfer**:
- Transfer latency
- Transfer success rate
- Bandwidth utilization

### Health Checks

- HTTP `/health` endpoint
- Periodic heartbeats from workers
- Load info updates every 10 seconds

## Future Enhancements

1. **Speculative Decoding**: Small draft model on decode nodes
2. **Context Parallelism**: Split long contexts across prefill nodes
3. **Elastic Scaling**: Auto-scale prefill/decode based on load
4. **Model Parallelism**: Pipeline parallelism for very large models
5. **Advanced Scheduling**: ML-based routing decisions
