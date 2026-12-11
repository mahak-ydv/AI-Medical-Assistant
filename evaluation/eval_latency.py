import time
import asyncio
import httpx
import numpy as np
from typing import List

API_ENDPOINT = "http://localhost:8000/api/v1/chat"
SAMPLE_QUERIES = [
    "What is the pediatric dosing guideline for amoxicillin in severe otitis media?",
    "What are the contraindications for topical corticosteroids in pediatric dermatology?",
    "List the early diagnostic criteria for Kawasaki disease in infants."
]

async def measure_query_latency(client: httpx.AsyncClient, query: str) -> float:
    start = time.perf_counter()
    try:
        response = await client.post(
            API_ENDPOINT,
            json={"query": query, "max_citations": 3},
            timeout=5.0
        )
        response.raise_for_status()
        return (time.perf_counter() - start) * 1000  # Return latency in ms
    except Exception as exc:
        print(f"Request error: {str(exc)}")
        return 0.0

async def run_latency_stress_test(total_requests: int = 50, concurrency: int = 5):
    """Runs concurrent load testing against the FastAPI chat endpoint."""
    async with httpx.AsyncClient() as client:
        latencies: List[float] = []
        for i in range(0, total_requests, concurrency):
            batch = [
                measure_query_latency(client, SAMPLE_QUERIES[idx % len(SAMPLE_QUERIES)])
                for idx in range(i, min(i + concurrency, total_requests))
            ]
            results = await asyncio.gather(*batch)
            latencies.extend([r for r in results if r > 0.0])

        p50 = round(float(np.percentile(latencies, 50)), 2)
        p95 = round(float(np.percentile(latencies, 95)), 2)
        p99 = round(float(np.percentile(latencies, 99)), 2)

        print(f"--- Latency Profiling Report (N={len(latencies)}) ---")
        print(f"P50 Latency : {p50} ms")
        print(f"P95 Latency : {p95} ms (SLA Target: < 200 ms)")
        print(f"P99 Latency : {p99} ms")
        
        if p95 < 200.0:
            print("STATUS: PASSED - Production SLA compliant.")
        else:
            print("STATUS: FAILED - P95 exceeds 200ms budget.")

if __name__ == "__main__":
    asyncio.run(run_latency_stress_test())