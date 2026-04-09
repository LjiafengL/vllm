# SPDX-License-Identifier: Apache-2.0
"""FastAPI router for disaggregated serving"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

from vllm_ascend_disagg.config import DisaggServerConfig
from vllm_ascend_disagg.server.disagg_server import AscendDisaggregatedServer
from vllm_ascend_disagg.protocol.models import (
    DisaggChatCompletionRequest,
    DisaggCompletionRequest,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting up...")
    if hasattr(app.state, "server"):
        await app.state.server.start()
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")
    if hasattr(app.state, "server"):
        await app.state.server.stop()


def create_app(config: DisaggServerConfig) -> FastAPI:
    """Create FastAPI application"""
    app = FastAPI(
        title="vLLM Ascend Disaggregated Server",
        description="Prefill-Decode disaggregated inference for Huawei Ascend NPU",
        version="0.1.0",
        lifespan=lifespan,
    )
    
    # Create server instance
    app.state.server = AscendDisaggregatedServer(config)
    app.state.config = config
    
    @app.get("/health")
    async def health():
        """Health check endpoint"""
        return {"status": "healthy", "role": config.node_role.value}
    
    @app.get("/v1/models")
    async def list_models():
        """List available models"""
        return {
            "object": "list",
            "data": [
                {
                    "id": config.model,
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm-ascend-disagg",
                }
            ]
        }
    
    @app.post("/v1/chat/completions")
    async def chat_completions(request: DisaggChatCompletionRequest):
        """Chat completions endpoint with disaggregated serving support"""
        try:
            if request.stream:
                # Streaming response
                async def generate_stream():
                    async for response in app.state.server.generate(request):
                        yield f"data: {response.model_dump_json()}\n\n"
                    yield "data: [DONE]\n\n"
                
                return StreamingResponse(
                    generate_stream(),
                    media_type="text/event-stream",
                )
            else:
                # Non-streaming response
                responses = []
                async for response in app.state.server.generate(request):
                    responses.append(response)
                
                if responses:
                    return responses[-1]  # Return final response
                else:
                    raise HTTPException(status_code=500, detail="No response generated")
        
        except Exception as e:
            logger.error(f"Error in chat_completions: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/v1/completions")
    async def completions(request: DisaggCompletionRequest):
        """Completions endpoint"""
        # Similar to chat_completions
        raise HTTPException(status_code=501, detail="Not implemented")
    
    @app.post("/v1/disagg/sessions/{request_id}/release")
    async def release_session(request_id: str):
        """Release a session and free KV cache"""
        if app.state.server.session_manager:
            await app.state.server.session_manager.delete_session(request_id)
            return {"status": "released", "request_id": request_id}
        return {"status": "no_session_manager"}
    
    @app.get("/v1/disagg/stats")
    async def get_stats():
        """Get server statistics"""
        stats = {
            "node_role": config.node_role.value,
        }
        
        if app.state.server.session_manager:
            stats["sessions"] = await app.state.server.session_manager.get_stats()
        
        return stats
    
    @app.post("/v1/disagg/nodes/heartbeat")
    async def node_heartbeat(request: Request):
        """Receive heartbeat from a node (internal use)"""
        data = await request.json()
        node_id = data.get("node_id")
        load_info = data.get("load_info")
        
        if app.state.server.router:
            # Update node load info
            pass
        
        return {"status": "ok"}
    
    return app


def run_server(config: DisaggServerConfig):
    """Run the server"""
    app = create_app(config)
    
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        workers=config.workers,
        log_level="info",
    )


if __name__ == "__main__":
    import sys
    
    # Load config from file or use defaults
    if len(sys.argv) > 1:
        config = DisaggServerConfig.from_yaml(sys.argv[1])
    else:
        # Default hybrid mode for testing
        from vllm_ascend_disagg.config import PrefillNodeConfig, DecodeNodeConfig
        config = DisaggServerConfig(
            node_role=NodeRole.HYBRID,
            model="meta-llama/Llama-2-7b-hf",
            prefill_nodes=[
                PrefillNodeConfig(
                    node_id="prefill-0",
                    ip="127.0.0.1",
                    port=8001,
                    npu_devices=[0, 1],
                )
            ],
            decode_nodes=[
                DecodeNodeConfig(
                    node_id="decode-0",
                    ip="127.0.0.1",
                    port=8002,
                    npu_devices=[2, 3],
                )
            ],
        )
    
    run_server(config)
