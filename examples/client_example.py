#!/usr/bin/env python3
"""Example client for disaggregated serving"""

import asyncio
import uuid
import aiohttp


async def chat_completion(session, server_url: str, messages: list, request_id: str = None):
    """Send a chat completion request"""
    
    if request_id is None:
        request_id = str(uuid.uuid4())
    
    payload = {
        "model": "meta-llama/Llama-2-7b-hf",
        "messages": messages,
        "stream": True,
        "max_tokens": 256,
        "temperature": 0.7,
        "request_id": request_id,  # Key for session persistence
    }
    
    async with session.post(
        f"{server_url}/v1/chat/completions",
        json=payload
    ) as response:
        async for line in response.content:
            line = line.decode('utf-8').strip()
            if line.startswith('data: '):
                data = line[6:]  # Remove 'data: ' prefix
                if data == '[DONE]':
                    break
                print(f"Response: {data}")


async def main():
    server_url = "http://localhost:8000"
    
    async with aiohttp.ClientSession() as session:
        # Example 1: New conversation
        print("=== Example 1: New conversation ===")
        request_id = str(uuid.uuid4())
        await chat_completion(
            session,
            server_url,
            [{"role": "user", "content": "Hello, how are you?"}],
            request_id=request_id
        )
        
        # Example 2: Continue conversation (same request_id)
        print("\n=== Example 2: Continue conversation ===")
        await chat_completion(
            session,
            server_url,
            [
                {"role": "user", "content": "Hello, how are you?"},
                {"role": "assistant", "content": "I'm doing well, thank you!"},
                {"role": "user", "content": "What can you help me with?"}
            ],
            request_id=request_id  # Same request_id for session persistence
        )
        
        # Example 3: New conversation (different request_id)
        print("\n=== Example 3: New conversation ===")
        await chat_completion(
            session,
            server_url,
            [{"role": "user", "content": "Tell me a joke"}],
            request_id=str(uuid.uuid4())
        )
        
        # Get stats
        print("\n=== Server Stats ===")
        async with session.get(f"{server_url}/v1/disagg/stats") as resp:
            stats = await resp.json()
            print(stats)


if __name__ == "__main__":
    asyncio.run(main())
