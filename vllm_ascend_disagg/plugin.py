# SPDX-License-Identifier: Apache-2.0
"""
Plugin registration for vLLM Ascend Disaggregated Serving.

This module registers the AscendKVConnector with vLLM's KVConnectorFactory.
"""

from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm_ascend_disagg.kv_transfer.ascend_connector import AscendKVConnector


def register_plugin():
    """Register AscendKVConnector with vLLM"""
    
    # Register the connector
    # Note: This is a simplified registration. 
    # Full integration would require modifying vLLM's connector factory
    # to support dynamic registration.
    
    try:
        # Attempt to register
        # In vLLM 0.13.0, connectors are typically registered via config
        # This is a placeholder for the actual registration mechanism
        
        # The connector can be specified in vLLM config:
        # --kv-transfer-config kv_connector=AscendKVConnector
        
        pass
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Failed to register plugin: {e}")


# Auto-register on import
register_plugin()
