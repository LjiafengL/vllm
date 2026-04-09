# Dockerfile for vLLM Ascend Disaggregated Serving
FROM ascendai/cann:8.0.0-ubuntu22.04-py3.10

# Install dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Python dependencies
COPY setup.py README.md ./
COPY vllm_ascend_disagg/ ./vllm_ascend_disagg/

# Install vLLM and vllm-ascend
RUN pip install --no-cache-dir \
    vllm==0.13.0 \
    vllm-ascend==0.13.0 \
    fastapi \
    uvicorn \
    pydantic \
    pyyaml \
    aiohttp \
    redis \
    etcd3

# Install this package
RUN pip install -e .

# Expose ports
EXPOSE 8000 8001 8002

# Default command
CMD ["python", "-m", "vllm_ascend_disagg.api.router"]
