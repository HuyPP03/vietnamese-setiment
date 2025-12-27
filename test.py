import requests
import json
import time
from typing import List, Dict

class SentimentAPIClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')
        
    def health_check(self) -> Dict:
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"❌ Health check failed: {e}")
            return None
    
    def predict_single(self, text: str) -> Dict:
        try:
            response = requests.post(
                f"{self.base_url}/predict",
                json={"text": text},
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"❌ Prediction failed: {e}")
            return None
    
    def predict_batch(self, texts: List[str]) -> Dict:
        try:
            response = requests.post(
                f"{self.base_url}/predict/batch",
                json={"texts": texts},
                timeout=30
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"❌ Batch prediction failed: {e}")
            return None
    
    def benchmark(self, texts: List[str], n_iterations: int = 10) -> Dict:
        latencies = []
        
        for i in range(n_iterations):
            for text in texts:
                start = time.time()
                result = self.predict_single(text)
                latency = time.time() - start
                
                if result:
                    latencies.append(latency)
        
        if latencies:
            return {
                "n_requests": len(latencies),
                "mean_latency": sum(latencies) / len(latencies),
                "min_latency": min(latencies),
                "max_latency": max(latencies),
                "p50_latency": sorted(latencies)[len(latencies) // 2],
                "p95_latency": sorted(latencies)[int(len(latencies) * 0.95)],
                "p99_latency": sorted(latencies)[int(len(latencies) * 0.99)]
            }
        return None


def run_comprehensive_tests(base_url: str = "http://localhost:8000"):
    client = SentimentAPIClient(base_url)
    
    print("="*70)
    print("🧪 TESTING SENTIMENT ANALYSIS API")
    print("="*70)
    
    print("\n1️⃣ Health Check Test")
    print("-" * 70)
    health = client.health_check()
    if health:
        print(f"✅ API is healthy")
        print(f"   Status: {health['status']}")
        print(f"   Model loaded: {health['model_loaded']}")
        print(f"   Device: {health['device']}")
    else:
        print("❌ API is not responding")
        return
    
    print("\n2️⃣ Single Prediction Tests")
    print("-" * 70)
    
    test_cases = [
        ("Giảng viên dạy rất hay và dễ hiểu", "POSITIVE"),
        ("Bài giảng nhàm chán và khó hiểu", "NEGATIVE"),
        ("Thầy rất nhiệt tình hỗ trợ sinh viên", "POSITIVE"),
        ("Nội dung quá khó, không theo kịp", "NEGATIVE")
    ]
    
    correct = 0
    total = len(test_cases)
    
    for text, expected in test_cases:
        result = client.predict_single(text)
        if result:
            predicted = result['sentiment']
            confidence = result['confidence']
            is_correct = predicted == expected
            
            status = "✅" if is_correct else "❌"
            print(f"\n{status} Text: {text}")
            print(f"   Expected: {expected} | Predicted: {predicted}")
            print(f"   Confidence: {confidence:.3f}")
            print(f"   Scores: {result['scores']}")
            
            if is_correct:
                correct += 1
    
    accuracy = correct / total
    print(f"\n📊 Accuracy: {correct}/{total} = {accuracy:.1%}")
    
    print("\n3️⃣ Batch Prediction Test")
    print("-" * 70)
    
    batch_texts = [tc[0] for tc in test_cases]
    batch_result = client.predict_batch(batch_texts)
    
    if batch_result:
        print(f"✅ Batch prediction successful")
        print(f"   Processed {len(batch_result['results'])} texts")
        print(f"   Total time: {batch_result['total_processing_time']:.3f}s")
        print(f"   Avg time per text: {batch_result['total_processing_time']/len(batch_result['results']):.3f}s")
    
    print("\n4️⃣ Performance Benchmark")
    print("-" * 70)
    
    print("Running benchmark (10 iterations)...")
    benchmark_texts = [
        "Thầy giảng bài rất tốt",
        "Môn học này khó quá"
    ]
    
    perf = client.benchmark(benchmark_texts, n_iterations=10)
    
    if perf:
        print(f"✅ Benchmark completed")
        print(f"   Total requests: {perf['n_requests']}")
        print(f"   Mean latency: {perf['mean_latency']*1000:.2f}ms")
        print(f"   Min latency: {perf['min_latency']*1000:.2f}ms")
        print(f"   Max latency: {perf['max_latency']*1000:.2f}ms")
        print(f"   P50 latency: {perf['p50_latency']*1000:.2f}ms")
        print(f"   P95 latency: {perf['p95_latency']*1000:.2f}ms")
        print(f"   P99 latency: {perf['p99_latency']*1000:.2f}ms")
    
    print("\n5️⃣ Edge Cases Test")
    print("-" * 70)
    
    edge_cases = [
        "abc xyz 123",  # Nonsense
        "😊😊😊",  # Emojis
        "AAAAA BBBBB",  # All caps
        "   ",  # Whitespace only (should fail)
        "Rất tốt! Excellent! 很好!",  # Mixed languages
    ]
    
    for text in edge_cases:
        result = client.predict_single(text)
        if result:
            print(f"✅ '{text[:30]}...'")
            print(f"   → {result['sentiment']} ({result['confidence']:.3f})")
        else:
            print(f"❌ '{text[:30]}...' - Failed")
    
    print("\n" + "="*70)
    print("🎉 TESTING COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    import sys
    
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    
    print(f"Testing API at: {base_url}\n")
    
    run_comprehensive_tests(base_url)