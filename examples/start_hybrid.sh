#!/bin/bash
# Start vLLM Ascend Disaggregated Server in HYBRID mode
# This runs both prefill and decode on the same machine

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${SCRIPT_DIR}/config_hybrid.yaml"

echo "Starting vLLM Ascend Disaggregated Server (HYBRID mode)"
echo "========================================================"
echo "Config: ${CONFIG_FILE}"
echo ""

# Check if running on Ascend NPU
if ! command -v npu-smi &> /dev/null; then
    echo "Warning: npu-smi not found. Make sure you're running on Ascend NPU."
fi

# Check Python environment
if ! python -c "import vllm_ascend_disagg" 2>/dev/null; then
    echo "Error: vllm_ascend_disagg not installed"
    echo "Please install with: pip install -e ."
    exit 1
fi

# Set environment variables
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_USE_V1=1
export VLLM_ENABLE_ASCEND_NPU=1

echo "Environment:"
echo "  ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"
echo "  VLLM_USE_V1=${VLLM_USE_V1}"
echo ""

# Start the server
echo "Starting server..."
python -m vllm_ascend_disagg.main \
    --config "${CONFIG_FILE}" \
    --node-role hybrid
