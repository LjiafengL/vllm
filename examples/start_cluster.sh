#!/bin/bash
# Start vLLM Ascend Disaggregated Server cluster
# Run this on each node with appropriate --role argument

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROLE=""
CONFIG_FILE=""

usage() {
    echo "Usage: $0 --role <router|prefill|decode> [--config <path>]"
    echo ""
    echo "Examples:"
    echo "  $0 --role router"
    echo "  $0 --role prefill --config /path/to/config.yaml"
    echo "  $0 --role decode"
    exit 1
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --role)
            ROLE="$2"
            shift 2
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --help)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

if [[ -z "$ROLE" ]]; then
    echo "Error: --role is required"
    usage
fi

# Set default config file based on role
if [[ -z "$CONFIG_FILE" ]]; then
    case $ROLE in
        router)
            CONFIG_FILE="${SCRIPT_DIR}/config_router.yaml"
            ;;
        prefill)
            CONFIG_FILE="${SCRIPT_DIR}/config_prefill_node.yaml"
            ;;
        decode)
            CONFIG_FILE="${SCRIPT_DIR}/config_decode_node.yaml"
            ;;
        *)
            echo "Error: Unknown role: $ROLE"
            usage
            ;;
    esac
fi

echo "Starting vLLM Ascend Disaggregated Server"
echo "========================================="
echo "Role: ${ROLE}"
echo "Config: ${CONFIG_FILE}"
echo ""

# Validate environment
if ! command -v npu-smi &> /dev/null; then
    echo "Warning: npu-smi not found. Make sure you're running on Ascend NPU."
fi

if ! python -c "import vllm_ascend_disagg" 2>/dev/null; then
    echo "Error: vllm_ascend_disagg not installed"
    echo "Please install with: pip install -e ."
    exit 1
fi

# Set environment variables based on role
case $ROLE in
    router)
        export VLLM_USE_V1=1
        ;;
    prefill|decode)
        export VLLM_USE_V1=1
        export VLLM_ENABLE_ASCEND_NPU=1
        ;;
esac

echo "Environment:"
echo "  VLLM_USE_V1=${VLLM_USE_V1}"
if [[ "$ROLE" != "router" ]]; then
    echo "  ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
fi
echo ""

# Start the server
echo "Starting ${ROLE} node..."
python -m vllm_ascend_disagg.main \
    --config "${CONFIG_FILE}" \
    --node-role "${ROLE}"
