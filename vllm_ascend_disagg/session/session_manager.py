# SPDX-License-Identifier: Apache-2.0
"""Session manager for disaggregated serving"""

import asyncio
import logging
import time
from typing import Optional, List, Dict

from vllm_ascend_disagg.config import SessionConfig
from vllm_ascend_disagg.protocol.models import SessionInfo, RequestStatus, NodeRole
from vllm_ascend_disagg.session.storage import (
    SessionStorage,
    MemorySessionStorage,
    RedisSessionStorage,
    EtcdSessionStorage,
)

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Manages request sessions in disaggregated serving cluster.
    
    Tracks request_id -> node mapping and session state.
    """
    
    def __init__(self, config: SessionConfig):
        self.config = config
        self._storage = self._create_storage()
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False
        
    def _create_storage(self) -> SessionStorage:
        """Create session storage backend"""
        if self.config.backend == "redis":
            return RedisSessionStorage(
                host=self.config.redis_host,
                port=self.config.redis_port,
                db=self.config.redis_db,
                password=self.config.redis_password,
                ttl_seconds=self.config.ttl_seconds,
            )
        elif self.config.backend == "etcd":
            return EtcdSessionStorage(
                endpoints=self.config.etcd_endpoints,
                ttl_seconds=self.config.ttl_seconds,
            )
        else:  # memory
            return MemorySessionStorage(ttl_seconds=self.config.ttl_seconds)
    
    async def start(self):
        """Start session manager"""
        self._running = True
        if self.config.backend == "memory":
            # Start cleanup task for memory backend
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info(f"SessionManager started with {self.config.backend} backend")
    
    async def stop(self):
        """Stop session manager"""
        self._running = False
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        logger.info("SessionManager stopped")
    
    async def create_session(
        self,
        request_id: str,
        node_id: str,
        node_role: NodeRole,
        prompt_tokens: int = 0
    ) -> SessionInfo:
        """Create a new session"""
        now = time.time()
        session = SessionInfo(
            request_id=request_id,
            current_node_id=node_id,
            node_role=node_role,
            status=RequestStatus.WAITING,
            created_at=now,
            last_update_time=now,
            expires_at=now + self.config.ttl_seconds,
            kv_cache_location=node_id if node_role == NodeRole.PREFILL else None,
            prompt_tokens=prompt_tokens,
        )
        await self._storage.set(session)
        logger.debug(f"Created session {request_id} on {node_id}")
        return session
    
    async def get_session(self, request_id: str) -> Optional[SessionInfo]:
        """Get session by request_id"""
        return await self._storage.get(request_id)
    
    async def update_session(
        self,
        request_id: str,
        node_id: Optional[str] = None,
        node_role: Optional[NodeRole] = None,
        status: Optional[RequestStatus] = None,
        kv_cache_location: Optional[str] = None,
        kv_cache_size_gb: Optional[float] = None,
        completion_tokens: Optional[int] = None,
    ) -> Optional[SessionInfo]:
        """Update session information"""
        session = await self._storage.get(request_id)
        if session is None:
            logger.warning(f"Session {request_id} not found for update")
            return None
        
        if node_id is not None:
            session.current_node_id = node_id
        if node_role is not None:
            session.node_role = node_role
        if status is not None:
            session.status = status
        if kv_cache_location is not None:
            session.kv_cache_location = kv_cache_location
        if kv_cache_size_gb is not None:
            session.kv_cache_size_gb = kv_cache_size_gb
        if completion_tokens is not None:
            session.completion_tokens = completion_tokens
        
        session.touch()
        await self._storage.set(session)
        return session
    
    async def delete_session(self, request_id: str) -> bool:
        """Delete a session"""
        result = await self._storage.delete(request_id)
        if result:
            logger.debug(f"Deleted session {request_id}")
        return result
    
    async def session_exists(self, request_id: str) -> bool:
        """Check if session exists"""
        return await self._storage.exists(request_id)
    
    async def touch_session(self, request_id: str) -> bool:
        """Update session TTL"""
        return await self._storage.touch(request_id)
    
    async def mark_prefill_start(self, request_id: str) -> Optional[SessionInfo]:
        """Mark session as starting prefill"""
        return await self.update_session(
            request_id,
            status=RequestStatus.PREFILLING
        )
    
    async def mark_transfer_start(self, request_id: str, decode_node: str) -> Optional[SessionInfo]:
        """Mark session as starting KV transfer"""
        session = await self.update_session(
            request_id,
            node_id=decode_node,
            node_role=NodeRole.DECODE,
            status=RequestStatus.TRANSFERRING,
        )
        if session:
            session.transfer_start_time = time.time()
            await self._storage.set(session)
        return session
    
    async def mark_transfer_complete(self, request_id: str) -> Optional[SessionInfo]:
        """Mark KV transfer as complete"""
        session = await self._storage.get(request_id)
        if session:
            session.transfer_end_time = time.time()
            session.status = RequestStatus.DECODING
            await self._storage.set(session)
            
            # Log transfer time
            if session.transfer_start_time:
                transfer_time = session.transfer_end_time - session.transfer_start_time
                logger.info(f"KV transfer for {request_id} completed in {transfer_time:.2f}s")
        return session
    
    async def mark_decode_start(self, request_id: str) -> Optional[SessionInfo]:
        """Mark session as starting decode"""
        return await self.update_session(
            request_id,
            status=RequestStatus.DECODING
        )
    
    async def mark_finished(
        self,
        request_id: str,
        completion_tokens: int
    ) -> Optional[SessionInfo]:
        """Mark session as finished"""
        return await self.update_session(
            request_id,
            status=RequestStatus.FINISHED,
            completion_tokens=completion_tokens
        )
    
    async def mark_failed(self, request_id: str) -> Optional[SessionInfo]:
        """Mark session as failed"""
        return await self.update_session(
            request_id,
            status=RequestStatus.FAILED
        )
    
    async def get_active_sessions(self) -> List[SessionInfo]:
        """Get all active sessions (not finished or failed)"""
        all_sessions = await self._storage.get_all_sessions()
        return [
            s for s in all_sessions
            if s.status not in (RequestStatus.FINISHED, RequestStatus.FAILED)
        ]
    
    async def get_sessions_by_node(self, node_id: str) -> List[SessionInfo]:
        """Get all sessions on a specific node"""
        all_sessions = await self._storage.get_all_sessions()
        return [
            s for s in all_sessions
            if s.current_node_id == node_id
        ]
    
    async def get_stats(self) -> Dict:
        """Get session statistics"""
        all_sessions = await self._storage.get_all_sessions()
        active = [s for s in all_sessions if s.status != RequestStatus.FINISHED]
        
        return {
            "total_sessions": len(all_sessions),
            "active_sessions": len(active),
            "by_status": {
                status.value: len([s for s in all_sessions if s.status == status])
                for status in RequestStatus
            },
        }
    
    async def _cleanup_loop(self):
        """Background task to cleanup expired sessions"""
        while self._running:
            try:
                await asyncio.sleep(60)  # Cleanup every 60 seconds
                if not self._running:
                    break
                    
                count = await self._storage.cleanup_expired()
                if count > 0:
                    logger.info(f"Cleaned up {count} expired sessions")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in cleanup loop: {e}")
