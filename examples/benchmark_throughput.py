#!/usr/bin/env python3
"""Benchmark throughput for disaggregated serving"""

import asyncio
import time
import statistics
import uuid
from concurrent.futures import ThreadPoolExecutor
import aiohttp
import argparse


async def send_request(session, server_url: str, prompt: str, request_id: str, 
                       max_tokens: int = 256):
    """Send a single request and measure time"""
    payload = {
        "model": "meta-llama/Llama-2-7b-hf",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "request_id": request_id,
    }
    
    start_time = time.time()
    async with session.post(
        f"{server_url}/v1/chat/completions",
        json=payload
    ) as response:
        result = await response.json()
    end_time = time.time()
    
    return {
        "latency": end_time - start_time,
        "tokens": result.get("usage", {}).get("completion_tokens", 0),
        "request_id": request_id,
    }


async def benchmark_concurrent(server_url: str, num_requests: int, 
                                concurrency: int, max_tokens: int):
    """Run concurrent benchmark"""
    
    prompts = [
        "Write a short story about artificial intelligence.",
        "Explain the theory of relativity in simple terms.",
        "What are the benefits of exercise?",
        "Describe the process of photosynthesis.",
        "How does a computer processor work?",
    ] * (num_requests // 5 + 1)
    prompts = prompts[:num_requests]
    
    latencies = []
    tokens_generated = []
    
    async with aiohttp.ClientSession() as session:
        semaphore = asyncio.Semaphore(concurrency)
        
        async def bounded_request(prompt: str, idx: int):
            async with semaphore:
                request_id = str(uuid.uuid4())
                result = await send_request(
                    session, server_url, prompt, request_id, max_tokens
                )
                latencies.append(result["latency"])
                tokens_generated.append(result["tokens"])
                return result
        
        start_time = time.time()
        tasks = [bounded_request(prompt, i) for i, prompt in enumerate(prompts)]
        await asyncio.gather(*tasks)
        total_time = time.time() - start_time
    
    # Calculate metrics
    total_tokens = sum(tokens_generated)
    throughput = total_tokens / total_time
    
    print(f"\n{'='*60}")
    print(f"Concurrent Benchmark Results")
    print(f"{'='*60}")
    print(f"Total requests: {num_requests}")
    print(f"Concurrency: {concurrency}")
    print(f"Max tokens per request: {max_tokens}")
    print(f"\nThroughput:")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Tokens/sec: {throughput:.2f}")
    print(f"  Requests/sec: {num_requests/total_time:.2f}")
    print(f"\nLatency (seconds):")
    print(f"  Mean: {statistics.mean(latencies):.3f}")
    print(f"  Median: {statistics.median(latencies):.3f}")
    print(f"  P99: {sorted(latencies)[int(len(latencies)*0.99)]:.3f}")
    print(f"  Min: {min(latencies):.3f}")
    print(f"  Max: {max(latencies):.3f}")
    print(f"\nToken Generation:")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Mean tokens/request: {statistics.mean(tokens_generated):.1f}")


async def benchmark_sustained(server_url: str, duration: int, 
                               qps: float, max_tokens: int):
    """Run sustained QPS benchmark"""
    
    prompts = [
        "Write a short story about artificial intelligence.",
        "Explain the theory of relativity.",
        "What are the benefits of exercise?",
    ]
    
    latencies = []
    tokens_generated = []
    request_count = 0
    
    async with aiohttp.ClientSession() as session:
        start_time = time.time()
        
        while time.time() - start_time < duration:
            request_start = time.time()
            prompt = prompts[request_count % len(prompts)]
            request_id = str(uuid.uuid4())
            
            result = await send_request(
                session, server_url, prompt, request_id, max_tokens
            )
            
            latencies.append(result["latency"])
            tokens_generated.append(result["tokens"])
            request_count += 1
            
            # Control QPS
            elapsed = time.time() - request_start
            sleep_time = max(0, 1.0/qps - elapsed)
            await asyncio.sleep(sleep_time)
    
    total_time = time.time() - start_time
    total_tokens = sum(tokens_generated)
    
    print(f"\n{'='*60}")
    print(f"Sustained QPS Benchmark Results")
    print(f"{'='*60}")
    print(f"Duration: {duration}s")
    print(f"Target QPS: {qps}")
    print(f"Actual QPS: {request_count/total_time:.2f}")
    print(f"Total requests: {request_count}")
    print(f"\nThroughput:")
    print(f"  Tokens/sec: {total_tokens/total_time:.2f}")
    print(f"\nLatency (seconds):")
    print(f"  Mean: {statistics.mean(latencies):.3f}")
    print(f"  P99: {sorted(latencies)[int(len(latencies)*0.99)]:.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark vLLM Ascend disaggregated serving"
    )
    parser.add_argument(
        "--server-url", 
        default="http://localhost:8000",
        help="Server URL"
    )
    parser.add_argument(
        "--mode",
        choices=["concurrent", "sustained"],
        default="concurrent",
        help="Benchmark mode"
    )
    
    # Concurrent mode args
    parser.add_argument(
        "--num-requests",
        type=int,
        default=100,
        help="Number of requests for concurrent mode"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Concurrent requests"
    )
    
    # Sustained mode args
    parser.add_argument(
        "--duration",
        type=int,
        default=60,
        help="Duration in seconds for sustained mode"
    )
    parser.add_argument(
        "--qps",
        type=float,
        default=1.0,
        help="Target QPS for sustained mode"
    )
    
    # Common args
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max tokens to generate"
    )
    
    args = parser.parse_args()
    
    if args.mode == "concurrent":
        asyncio.run(benchmark_concurrent(
            args.server_url, args.num_requests, 
            args.concurrency, args.max_tokens
        ))
    else:
        asyncio.run(benchmark_sustained(
            args.server_url, args.duration, 
            args.qps, args.max_tokens
        ))


if __name__ == "__main__":
    main()
