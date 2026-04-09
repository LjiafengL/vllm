#!/usr/bin/env python3
"""Benchmark end-to-end latency breakdown for disaggregated serving"""

import asyncio
import time
import statistics
import uuid
import aiohttp
import argparse
from dataclasses import dataclass
from typing import Optional


@dataclass
class LatencyBreakdown:
    total: float
    ttfb: float  # Time to first byte
    ttft: float  # Time to first token
    inter_token: float  # Average inter-token latency
    tokens: int


async def measure_streaming_latency(
    session, server_url: str, prompt: str, request_id: str
) -> LatencyBreakdown:
    """Measure detailed latency for streaming request"""
    
    payload = {
        "model": "meta-llama/Llama-2-7b-hf",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": 256,
        "temperature": 0.7,
        "request_id": request_id,
    }
    
    start_time = time.time()
    first_byte_time = None
    first_token_time = None
    token_times = []
    token_count = 0
    
    async with session.post(
        f"{server_url}/v1/chat/completions",
        json=payload
    ) as response:
        async for line in response.content:
            line = line.decode('utf-8').strip()
            if line.startswith('data: '):
                data = line[6:]
                if data == '[DONE]':
                    break
                
                current_time = time.time()
                
                if first_byte_time is None:
                    first_byte_time = current_time
                
                token_count += 1
                if token_count == 1:
                    first_token_time = current_time
                else:
                    token_times.append(current_time)
    
    end_time = time.time()
    
    total_time = end_time - start_time
    ttfb = first_byte_time - start_time if first_byte_time else 0
    ttft = first_token_time - start_time if first_token_time else 0
    
    # Calculate inter-token latency
    if len(token_times) > 1:
        inter_token_latencies = [
            token_times[i] - token_times[i-1] 
            for i in range(1, len(token_times))
        ]
        inter_token = statistics.mean(inter_token_latencies)
    else:
        inter_token = 0
    
    return LatencyBreakdown(
        total=total_time,
        ttfb=ttfb,
        ttft=ttft,
        inter_token=inter_token,
        tokens=token_count
    )


async def benchmark_latency(server_url: str, num_requests: int, 
                            prompt_lengths: list):
    """Benchmark latency with different prompt lengths"""
    
    results = {length: [] for length in prompt_lengths}
    
    async with aiohttp.ClientSession() as session:
        for length in prompt_lengths:
            print(f"\nTesting prompt length: {length} tokens...")
            
            # Generate prompt of approximate length
            prompt = "Hello " * (length // 2)
            
            for i in range(num_requests):
                request_id = str(uuid.uuid4())
                latency = await measure_streaming_latency(
                    session, server_url, prompt, request_id
                )
                results[length].append(latency)
                await asyncio.sleep(0.1)  # Brief pause between requests
    
    # Print results
    print(f"\n{'='*80}")
    print(f"Latency Benchmark Results")
    print(f"{'='*80}")
    print(f"Requests per prompt length: {num_requests}")
    
    for length in prompt_lengths:
        latencies = results[length]
        
        print(f"\nPrompt Length: ~{length} tokens")
        print(f"{'-'*40}")
        
        metrics = {
            "Total Latency (s)": [l.total for l in latencies],
            "TTFB (s)": [l.ttfb for l in latencies],
            "TTFT (s)": [l.ttft for l in latencies],
            "Inter-Token (ms)": [l.inter_token * 1000 for l in latencies],
            "Tokens Generated": [l.tokens for l in latencies],
        }
        
        for name, values in metrics.items():
            if values:
                mean_val = statistics.mean(values)
                p99_val = sorted(values)[int(len(values)*0.99)]
                print(f"  {name:20s}: Mean={mean_val:.3f}, P99={p99_val:.3f}")


async def benchmark_prefill_decode_split(server_url: str, num_requests: int):
    """Benchmark the split between prefill and decode phases"""
    
    # First request (includes prefill)
    prompt = "Explain quantum computing in detail."
    
    prefill_latencies = []
    decode_latencies = []
    
    async with aiohttp.ClientSession() as session:
        for i in range(num_requests):
            # New request (prefill + decode)
            request_id = str(uuid.uuid4())
            start = time.time()
            latency = await measure_streaming_latency(
                session, server_url, prompt, request_id
            )
            prefill_latencies.append(latency.total)
            
            await asyncio.sleep(0.5)
            
            # Same session (decode only)
            start = time.time()
            latency2 = await measure_streaming_latency(
                session, server_url, "What about applications?", request_id
            )
            decode_latencies.append(latency2.total)
            
            await asyncio.sleep(0.5)
    
    print(f"\n{'='*60}")
    print(f"Prefill vs Decode Latency Split")
    print(f"{'='*60}")
    print(f"Prefill phase (mean): {statistics.mean(prefill_latencies):.3f}s")
    print(f"Decode phase (mean):  {statistics.mean(decode_latencies):.3f}s")
    print(f"Speedup: {statistics.mean(prefill_latencies)/statistics.mean(decode_latencies):.2f}x")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark latency for disaggregated serving"
    )
    parser.add_argument(
        "--server-url", 
        default="http://localhost:8000",
        help="Server URL"
    )
    parser.add_argument(
        "--mode",
        choices=["breakdown", "prefill_decode"],
        default="breakdown",
        help="Benchmark mode"
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=10,
        help="Number of requests per test"
    )
    parser.add_argument(
        "--prompt-lengths",
        type=int,
        nargs="+",
        default=[128, 512, 1024, 2048],
        help="Prompt lengths to test"
    )
    
    args = parser.parse_args()
    
    if args.mode == "breakdown":
        asyncio.run(benchmark_latency(
            args.server_url, args.num_requests, args.prompt_lengths
        ))
    else:
        asyncio.run(benchmark_prefill_decode_split(
            args.server_url, args.num_requests
        ))


if __name__ == "__main__":
    main()
