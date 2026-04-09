# SPDX-License-Identifier: Apache-2.0
"""Session storage backends"""

import json
import time
from abc import ABC, abstractmethod
from typing import Dict, Optional, List
import logging

from vllm_ascend_disagg.protocol.models import SessionInfo, NodeRole, RequestStatus

logger = logging.getLogger(__name__)


class SessionStorage(ABC):
    """Abstract session storage"""
    
    @abstractmethod
    async def get(self, request_id: str) -> Optional[SessionInfo]:
        """Get session by request_id"""
        pass
    
    @abstractmethod
    async def set(self, session: SessionInfo) -> None:
        """Save or update session"""
        pass
    
    @abstractmethod
    async def delete(self, request_id: str) -> bool:
        """Delete session"""
        pass
    
    @abstractmethod
    async def exists(self, request_id: str) -> bool:
        """Check if session exists"""
        pass
    
    @abstractmethod
    async def touch(self, request_id: str) -> bool:
        """Update session TTL"""
        pass
    
    @abstractmethod
    async def cleanup_expired(self) -> int:
        """Clean up expired sessions, return count of deleted"""
        pass
    
    @abstractmethod
    async def get_all_sessions(self) -> List[SessionInfo]:
        """Get all active sessions (for debugging)"""
        pass
    
    def _session_to_dict(self, session: SessionInfo) -> dict:
        """Convert SessionInfo to dict"""
        return {
            "request_id": session.request_id,
            "current_node_id": session.current_node_id,
            "node_role": session.node_role.value,
            "status": session.status.value,
            "created_at": session.created_at,
            "last_update_time": session.last_update_time,
            "expires_at": session.expires_at,
            "kv_cache_location": session.kv_cache_location,
            "kv_cache_size_gb": session.kv_cache_size_gb,
            "transfer_start_time": session.transfer_start_time,
            "transfer_end_time": session.transfer_end_time,
            "prompt_tokens": session.prompt_tokens,
            "completion_tokens": session.completion_tokens,
        }
    
    def _session_from_dict(self, data: dict) -> SessionInfo:
        """Create SessionInfo from dict"""
        return SessionInfo(
            request_id=data["request_id"],
            current_node_id=data["current_node_id"],
            node_role=NodeRole(data["node_role"]),
            status=RequestStatus(data["status"]),
            created_at=data["created_at"],
            last_update_time=data["last_update_time"],
            expires_at=data["expires_at"],
            kv_cache_location=data.get("kv_cache_location"),
            kv_cache_size_gb=data.get("kv_cache_size_gb", 0.0),
            transfer_start_time=data.get("transfer_start_time"),
            transfer_end_time=data.get("transfer_end_time"),
            prompt_tokens=data.get("prompt_tokens", 0),
            completion_tokens=data.get("completion_tokens", 0),
        )


class MemorySessionStorage(SessionStorage):
    """In-memory session storage"""
    
    def __init__(self, ttl_seconds: int = 3600):
        self._sessions: Dict[str, SessionInfo] = {}
        self._ttl_seconds = ttl_seconds
        self._last_cleanup = time.time()
        
    async def get(self, request_id: str) -> Optional[SessionInfo]:
        await self._maybe_cleanup()
        
        session = self._sessions.get(request_id)
        if session is None:
            return None
        
        if session.is_expired():
            del self._sessions[request_id]
            return None
        
        return session
    
    async def set(self, session: SessionInfo) -> None:
        # Update expiry
        session.expires_at = time.time() + self._ttl_seconds
        self._sessions[session.request_id] = session
        await self._maybe_cleanup()
    
    async def delete(self, request_id: str) -> bool:
        if request_id in self._sessions:
            del self._sessions[request_id]
            return True
        return False
    
    async def exists(self, request_id: str) -> bool:
        session = await self.get(request_id)
        return session is not None
    
    async def touch(self, request_id: str) -> bool:
        session = await self.get(request_id)
        if session is None:
            return False
        
        session.touch()
        session.expires_at = time.time() + self._ttl_seconds
        return True
    
    async def cleanup_expired(self) -> int:
        now = time.time()
        expired = [
            req_id for req_id, session in self._sessions.items()
            if session.is_expired()
        ]
        for req_id in expired:
            del self._sessions[req_id]
        return len(expired)
    
    async def get_all_sessions(self) -> List[SessionInfo]:
        await self._maybe_cleanup()
        return list(self._sessions.values())
    
    async def _maybe_cleanup(self):
        """Periodic cleanup of expired sessions"""
        now = time.time()
        if now - self._last_cleanup > 60:  # Cleanup every 60 seconds
            await self.cleanup_expired()
            self._last_cleanup = now


class RedisSessionStorage(SessionStorage):
    """Redis-based session storage"""
    
    def __init__(self, host: str = "localhost", port: int = 6379, 
                 db: int = 0, password: Optional[str] = None,
                 ttl_seconds: int = 3600):
        try:
            import redis.asyncio as redis
        except ImportError:
            raise ImportError("redis package is required for RedisSessionStorage")
        
        self._redis = redis.Redis(
            host=host,
            port=port,
            db=db,
            password=password,
            decode_responses=True
        )
        self._ttl_seconds = ttl_seconds
        self._key_prefix = "vllm_disagg:session:"
        
    def _key(self, request_id: str) -> str:
        return f"{self._key_prefix}{request_id}"
    
    async def get(self, request_id: str) -> Optional[SessionInfo]:
        try:
            data = await self._redis.get(self._key(request_id))
            if data is None:
                return None
            return self._session_from_dict(json.loads(data))
        except Exception as e:
            logger.error(f"Redis get error: {e}")
            return None
    
    async def set(self, session: SessionInfo) -> None:
        try:
            key = self._key(session.request_id)
            data = json.dumps(self._session_to_dict(session))
            await self._redis.setex(key, self._ttl_seconds, data)
        except Exception as e:
            logger.error(f"Redis set error: {e}")
    
    async def delete(self, request_id: str) -> bool:
        try:
            result = await self._redis.delete(self._key(request_id))
            return result > 0
        except Exception as e:
            logger.error(f"Redis delete error: {e}")
            return False
    
    async def exists(self, request_id: str) -> bool:
        try:
            return await self._redis.exists(self._key(request_id)) > 0
        except Exception as e:
            logger.error(f"Redis exists error: {e}")
            return False
    
    async def touch(self, request_id: str) -> bool:
        try:
            return await self._redis.expire(self._key(request_id), self._ttl_seconds)
        except Exception as e:
            logger.error(f"Redis touch error: {e}")
            return False
    
    async def cleanup_expired(self) -> int:
        """Redis auto-cleans expired keys, no manual cleanup needed"""
        return 0
    
    async def get_all_sessions(self) -> List[SessionInfo]:
        """Get all sessions (scan all keys with prefix)"""
        try:
            sessions = []
            async for key in self._redis.scan_iter(match=f"{self._key_prefix}*"):
                data = await self._redis.get(key)
                if data:
                    sessions.append(self._session_from_dict(json.loads(data)))
            return sessions
        except Exception as e:
            logger.error(f"Redis get_all error: {e}")
            return []


class EtcdSessionStorage(SessionStorage):
    """etcd-based session storage (for high availability)"""
    
    def __init__(self, endpoints: List[str] = None, ttl_seconds: int = 3600):
        if endpoints is None:
            endpoints = ["localhost:2379"]
        
        try:
            import etcd3
        except ImportError:
            raise ImportError("etcd3 package is required for EtcdSessionStorage")
        
        self._etcd = etcd3.client(host=endpoints[0].split(":")[0],
                                  port=int(endpoints[0].split(":")[1]))
        self._ttl_seconds = ttl_seconds
        self._key_prefix = "/vllm_disagg/sessions/"
        
    def _key(self, request_id: str) -> str:
        return f"{self._key_prefix}{request_id}"
    
    async def get(self, request_id: str) -> Optional[SessionInfo]:
        try:
            value, _ = self._etcd.get(self._key(request_id))
            if value is None:
                return None
            return self._session_from_dict(json.loads(value.decode()))
        except Exception as e:
            logger.error(f"etcd get error: {e}")
            return None
    
    async def set(self, session: SessionInfo) -> None:
        try:
            key = self._key(session.request_id)
            data = json.dumps(self._session_to_dict(session))
            # etcd leases for TTL
            lease = self._etcd.lease(self._ttl_seconds)
            self._etcd.put(key, data, lease=lease)
        except Exception as e:
            logger.error(f"etcd set error: {e}")
    
    async def delete(self, request_id: str) -> bool:
        try:
            self._etcd.delete(self._key(request_id))
            return True
        except Exception as e:
            logger.error(f"etcd delete error: {e}")
            return False
    
    async def exists(self, request_id: str) -> bool:
        try:
            value, _ = self._etcd.get(self._key(request_id))
            return value is not None
        except Exception as e:
            logger.error(f"etcd exists error: {e}")
            return False
    
    async def touch(self, request_id: str) -> bool:
        """Update TTL by re-setting the value"""
        session = await self.get(request_id)
        if session is None:
            return False
        await self.set(session)
        return True
    
    async def cleanup_expired(self) -> int:
        """etcd auto-cleans expired leases"""
        return 0
    
    async def get_all_sessions(self) -> List[SessionInfo]:
        try:
            sessions = []
            for value, _ in self._etcd.get_prefix(self._key_prefix):
                if value:
                    sessions.append(self._session_from_dict(json.loads(value.decode())))
            return sessions
        except Exception as e:
            logger.error(f"etcd get_all error: {e}")
            return []
