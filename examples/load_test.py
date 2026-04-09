#!/usr/bin/env python3
"""Load testing with variable traffic patterns"""

import asyncio
import time
import random
import uuid
import aiohttp
import argparse
from dataclasses import dataclass
from typing import List, Dict
import statistics


@dataclass
class LoadPattern:
    name: str
    duration: int
    base_qps: float
    variation: float


class LoadTester:
    def __init__(self, server_url: str, max_tokens: int = 128):
        self.server_url = server_url
        self.max_tokens = max_tokens
        self.results: List[Dict] = []
        
    async def send_request(self, session: aiohttp.ClientSession, 
                          prompt: str) -> Dict:
        """Send a single request"""
        request_id = str(uuid.uuid4())
        payload = {
            "model": "meta-llama/Llama-2-7b-hf",
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "max_tokens": self.max_tokens,
            "temperature": 0.7,
            "request_id": request_id,
        }
        
        start = time.time()
        try:
            async with session.post(
                f"{self.server_url}/v1/chat/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=300)
            ) as response:
                result = await response.json()
                latency = time.time() - start
                
                return {
                    "success": True,
                    "latency": latency,
                    "tokens": result.get("usage", {}).get("completion_tokens", 0),
                    "request_id": request_id,
                }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "latency": time.time() - start,
                "request_id": request_id,
            }
    
    async def run_pattern(self, pattern: LoadPattern, session: aiohttp.ClientSession):
        """Run a specific load pattern"""
        print(f"\nStarting pattern: {pattern.name}")
        print(f"  Duration: {pattern.duration}s")
        print(f"  Base QPS: {pattern.base_qps}")
        
        start_time = time.time()
        requests_sent = 0
        
        while time.time() - start_time < pattern.duration:
            # Calculate current QPS with variation
            variation = random.uniform(-pattern.variation, pattern.variation)
            current_qps = pattern.base_qps * (1 + variation)
            interval = 1.0 / max(current_qps, 0.1)
            
            # Send request
            prompts = [
                "What is machine learning?",
                "Explain neural networks.",
                "How does backpropagation work?",
                "What are transformers?",
                "Describe attention mechanisms.",
            ]
            prompt = random.choice(prompts)
            
            result = await self.send_request(session, prompt)
            self.results.append({**result, "pattern": pattern.name})
            requests_sent += 1
            
            # Wait for next request
            await asyncio.sleep(interval)
        
        print(f"  Requests sent: {requests_sent}")
        return requests_sent
    
    def print_stats(self):
        """Print test statistics"""
        print(f"\n{'='*60}")
        print(f"Load Test Results")
        print(f"{'='*60}")
        
        # Group by pattern
        patterns = {}
        for r in self.results:
            p = r.get("pattern", "unknown")
            if p not in patterns:
                patterns[p] = []
            patterns[p].append(r)
        
        for pattern_name, results in patterns.items():
            print(f"\nPattern: {pattern_name}")
            print(f"{'-'*40}")
            
            successes = [r for r in results if r.get("success")]
            failures = [r for r in results if not r.get("success")]
            
            print(f"  Total requests: {len(results)}")
            print(f"  Success: {len(successes)} ({100*len(successes)/len(results):.1f}%)")
            print(f"  Failures: {len(failures)}")
            
            if successes:
                latencies = [r["latency"] for r in successes]
                tokens = [r.get("tokens", 0) for r in successes]
                
                print(f"\n  Latency (s):")
                print(f"    Mean: {statistics.mean(latencies):.3f}")
                print(f"    P50: {statistics.median(latencies):.3f}")
                print(f"    P99: {sorted(latencies)[int(len(latencies)*0.99)]:.3f}")
                
                if tokens:
                    print(f"\n  Token generation:")
                    print(f"    Total: {sum(tokens)}")
                    print(f"    Throughput: {sum(tokens)/sum(latencies):.2f} tokens/s")
            
            if failures:
                print(f"\n  Errors:")
                errors = {}
                for r in failures:
                    err = r.get("error", "unknown")
                    errors[err] = errors.get(err, 0) + 1
                for err, count in errors.items():
                    print(f"    {err}: {count}")


def create_patterns(scenario: str) -> List[LoadPattern]:
    """Create load patterns for different scenarios"""
    
    if scenario == "steady":
        return [
            LoadPattern("warmup", 30, 1.0, 0.1),
            LoadPattern("steady_low", 60, 5.0, 0.2),
            LoadPattern("steady_high", 60, 10.0, 0.2),
            LoadPattern("cooldown", 30, 2.0, 0.1),
        ]
    elif scenario == "spike":
        return [
            LoadPattern("normal", 60, 2.0, 0.2),
            LoadPattern("spike", 30, 20.0, 0.5),
            LoadPattern("recovery", 60, 2.0, 0.3),
        ]
    elif scenario == "ramp":
        return [
            LoadPattern("ramp_up_1", 30, 1.0, 0.1),
            LoadPattern("ramp_up_2", 30, 5.0, 0.2),
            LoadPattern("ramp_up_3", 30, 10.0, 0.2),
            LoadPattern("peak", 60, 15.0, 0.3),
            LoadPattern("ramp_down", 60, 5.0, 0.2),
        ]
    else:
        return [
            LoadPattern("mixed", 120, 5.0, 0.5),
        ]


async def main():
    parser = argparse.ArgumentParser(description="Load test disaggregated serving")
    parser.add_argument("--server-url", default="http://localhost:8000")
    parser.add_argument("--scenario", choices=["steady", "spike", "ramp", "mixed"],
                       default="steady")
    parser.add_argument("--max-tokens", type=int, default=128)
    
    args = parser.parse_args()
    
    patterns = create_patterns(args.scenario)
    tester = LoadTester(args.server_url, args.max_tokens)
    
    async with aiohttp.ClientSession() as session:
        for pattern in patterns:
            await tester.run_pattern(pattern, session)
    
    tester.print_stats()


if __name__ == "__main__":
    asyncio.run(main())
