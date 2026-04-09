# vLLM Ascend Disaggregated Serving Examples

This directory contains example configurations and scripts for running vLLM Ascend disaggregated serving.

## Architecture Overview

```
┌─────────────┐      ┌──────────────────┐      ┌──────────────┐
│   Client    │─────▶│  Router (8000)   │─────▶│ Prefill Node │
│             │      │                  │      │   (8001)     │
└─────────────┘      │ - Request routing│      └──────────────┘
                     │ - Session mgmt   │              │
                     │ - Load balancing │              ▼
                     └──────────────────┘      ┌──────────────┐
                                                │  KV Transfer │
                                                │    (HCCP)    │
                                                └──────────────┘
                                                         │
                     ┌──────────────────┐               ▼
                     │  Decode Node(s)  │◀─────▶┌──────────────┐
                     │    (8002)        │       │ Decode Node  │
                     │ - Token generate │       │   (8002)     │
                     └──────────────────┘       └──────────────┘
```

## Quick Start

### 1. Single Node Test (HYBRID Mode)

For testing on a single machine with multiple NPUs:

```bash
# Start the server
python -m vllm_ascend_disagg.main \
    --config examples/config_hybrid.yaml \
    --node-role hybrid
```

### 2. Multi-Node Deployment

#### Start Router Node
```bash
python -m vllm_ascend_disagg.main \
    --config examples/config_router.yaml \
    --node-role router
```

#### Start Prefill Node (on machine with NPUs 0-3)
```bash
# On 192.168.1.10
python -m vllm_ascend_disagg.main \
    --config examples/config_prefill_node.yaml \
    --node-role prefill
```

#### Start Decode Node (on machine with NPUs 0-3)
```bash
# On 192.168.1.20
python -m vllm_ascend_disagg.main \
    --config examples/config_decode_node.yaml \
    --node-role decode
```

### 3. Test with Client

```bash
python examples/client_example.py
```

## Configuration Files

| File | Description |
|------|-------------|
| `config_hybrid.yaml` | Single-node test with both prefill and decode |
| `config_router.yaml` | Router-only node configuration |
| `config_prefill_node.yaml` | Prefill-only node configuration |
| `config_decode_node.yaml` | Decode-only node configuration |

## Example Scripts

| Script | Description |
|--------|-------------|
| `client_example.py` | Basic client with session persistence |
| `benchmark_throughput.py` | Throughput benchmarking |
| `benchmark_latency.py` | Latency benchmarking |
| `load_test.py` | Concurrent load testing |
| `docker-compose.yml` | Multi-node Docker deployment |

## Performance Tuning

### For Prefill Nodes
- Increase `max_num_batched_tokens` for better throughput with long contexts
- Use tensor parallelism for large models
- Enable KV cache quantization to reduce transfer bandwidth

### For Decode Nodes
- Increase `max_concurrent_reqs` for higher throughput
- Use pipeline parallelism for multi-NPU setups
- Tune `max_batch_size` based on model size

### For KV Transfer
- Use HCCP backend for best performance on Ascend NPUs
- Enable quantization (8-bit or 4-bit) to reduce transfer overhead
- Tune `buffer_size_gb` based on model size and batch size

## Troubleshooting

### Connection Issues
- Verify all nodes can reach each other on the specified ports
- Check firewall rules for HCCP communication
- Ensure Redis/etcd is accessible for session storage

### Performance Issues
- Monitor KV transfer bandwidth with `npu-smi`
- Check for HCCP communication errors in logs
- Verify NPU memory usage is within limits

### Session Issues
- Verify Redis/etcd connectivity
- Check session TTL configuration
- Monitor session storage with `redis-cli` or `etcdctl`
