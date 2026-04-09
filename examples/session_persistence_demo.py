#!/usr/bin/env python3
"""Demo showing session persistence across multiple turns"""

import asyncio
import uuid
import aiohttp


class ConversationSession:
    """Manages a conversation session with the disaggregated server"""
    
    def __init__(self, server_url: str, model: str = "meta-llama/Llama-2-7b-hf"):
        self.server_url = server_url
        self.model = model
        self.request_id = str(uuid.uuid4())
        self.messages = []
        
    async def send_message(self, session: aiohttp.ClientSession, 
                          content: str) -> str:
        """Send a message and get response"""
        
        self.messages.append({"role": "user", "content": content})
        
        payload = {
            "model": self.model,
            "messages": self.messages,
            "stream": False,
            "max_tokens": 512,
            "temperature": 0.7,
            "request_id": self.request_id,  # Same ID for session persistence
        }
        
        async with session.post(
            f"{self.server_url}/v1/chat/completions",
            json=payload
        ) as response:
            result = await response.json()
            
        assistant_message = result["choices"][0]["message"]["content"]
        self.messages.append({"role": "assistant", "content": assistant_message})
        
        return assistant_message
    
    async def get_session_info(self, session: aiohttp.ClientSession) -> dict:
        """Get session information from server"""
        async with session.get(
            f"{self.server_url}/v1/disagg/session/{self.request_id}"
        ) as response:
            return await response.json()


async def demo_multi_turn_conversation():
    """Demo: Multi-turn conversation with session persistence"""
    
    server_url = "http://localhost:8000"
    
    print("="*60)
    print("Session Persistence Demo")
    print("="*60)
    
    async with aiohttp.ClientSession() as http_session:
        # Create a conversation session
        conversation = ConversationSession(server_url)
        
        print(f"\nSession ID: {conversation.request_id}")
        print("-"*60)
        
        # Turn 1: Initial question (goes to prefill node)
        print("\n[Turn 1] User: What is machine learning?")
        response1 = await conversation.send_message(
            http_session, 
            "What is machine learning?"
        )
        print(f"[Turn 1] Assistant: {response1[:200]}...")
        
        # Get session info
        info1 = await conversation.get_session_info(http_session)
        print(f"\n  Session info: {info1}")
        
        # Turn 2: Follow-up question (stays on decode node)
        print("\n[Turn 2] User: What are some common algorithms?")
        response2 = await conversation.send_message(
            http_session,
            "What are some common algorithms?"
        )
        print(f"[Turn 2] Assistant: {response2[:200]}...")
        
        info2 = await conversation.get_session_info(http_session)
        print(f"\n  Session info: {info2}")
        
        # Turn 3: Another follow-up
        print("\n[Turn 3] User: Can you explain neural networks?")
        response3 = await conversation.send_message(
            http_session,
            "Can you explain neural networks?"
        )
        print(f"[Turn 3] Assistant: {response3[:200]}...")
        
        info3 = await conversation.get_session_info(http_session)
        print(f"\n  Session info: {info3}")
        
        print("\n" + "="*60)
        print("Summary:")
        print(f"  Total turns: 3")
        print(f"  Session persisted across all turns: {info3.get('exists', False)}")
        print("="*60)


async def demo_parallel_sessions():
    """Demo: Multiple concurrent sessions"""
    
    server_url = "http://localhost:8000"
    
    print("\n" + "="*60)
    print("Parallel Sessions Demo")
    print("="*60)
    
    async with aiohttp.ClientSession() as http_session:
        # Create multiple conversation sessions
        sessions = [
            ConversationSession(server_url),
            ConversationSession(server_url),
            ConversationSession(server_url),
        ]
        
        topics = [
            "Explain quantum computing",
            "Describe climate change",
            "What is blockchain?",
        ]
        
        # Send all first messages concurrently
        tasks = [
            session.send_message(http_session, topic)
            for session, topic in zip(sessions, topics)
        ]
        
        print("\nSending 3 concurrent initial requests...")
        responses = await asyncio.gather(*tasks)
        
        for i, (session, response) in enumerate(zip(sessions, responses)):
            print(f"\n  Session {i+1} ({session.request_id[:8]}...): {response[:100]}...")
        
        # Continue each session with follow-ups
        follow_ups = [
            "What are the applications?",
            "What can we do about it?",
            "How does it work?",
        ]
        
        print("\nSending follow-up questions...")
        tasks = [
            session.send_message(http_session, follow_up)
            for session, follow_up in zip(sessions, follow_ups)
        ]
        
        responses = await asyncio.gather(*tasks)
        
        for i, (session, response) in enumerate(zip(sessions, responses)):
            info = await session.get_session_info(http_session)
            print(f"\n  Session {i+1}:")
            print(f"    Status: {info.get('status', 'unknown')}")
            print(f"    Current node: {info.get('current_node_id', 'unknown')}")
            print(f"    Response: {response[:100]}...")


async def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-url", default="http://localhost:8000")
    parser.add_argument("--demo", choices=["conversation", "parallel", "all"],
                       default="all")
    args = parser.parse_args()
    
    if args.demo in ["conversation", "all"]:
        await demo_multi_turn_conversation()
    
    if args.demo in ["parallel", "all"]:
        await demo_parallel_sessions()


if __name__ == "__main__":
    asyncio.run(main())
