# SPDX-License-Identifier: Apache-2.0
"""
vLLM Ascend Disaggregated Serving

A disaggregated inference server for Huawei Ascend NPU, 
supporting prefill-decode separation similar to NVIDIA Dynamo.
"""

__version__ = "0.1.0"

from vllm_ascend_disagg.config.config import DisaggServerConfig, NodeRole, KVTransferBackend
from vllm_ascend_disagg.router.request_router import RequestRouter
from vllm_ascend_disagg.session.session_manager import SessionManager

__all__ = [
    "DisaggServerConfig",
    "NodeRole", 
    "KVTransferBackend",
    "RequestRouter",
    "SessionManager",
]
