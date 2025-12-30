#!/usr/bin/env python3
"""
Automated Testing Script for GPU/CPU Optimization
Tests all components and verifies performance
"""

import time
import sys
from pathlib import Path

def test_device_manager():
    """Test device manager functionality"""
    print("\n" + "="*60)
    print("  Testing Device Manager")
    print("="*60)
    
    try:
        from utils.device_manager import device_manager
        
        print("✅ Device Manager imported successfully")
        
        # Test methods
        device = device_manager.get_device()
        print(f"✅ Device detected: {device}")
        
        device_type = device_manager.get_device_type()
        print(f"✅ Device type: {device_type}")
        
        is_gpu = device_manager.is_gpu_available()
        print(f"✅ GPU available: {is_gpu}")
        
        config = device_manager.get_model_config()
        print(f"✅ Model config retrieved (keys: {len(config)})")
        
        inf_config = device_manager.get_inference_config()
        print(f"✅ Inference config retrieved (keys: {len(inf_config)})")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_model_loading():
    """Test model loading with device optimization"""
    print("\n" + "="*60)
    print("  Testing Model Loading")
    print("="*60)
    
    try:
        print("⏳ Loading model (this may take 30-60 seconds)...")
        start = time.time()
        
        from inference.load_model import load_model
        model, tokenizer = load_model()
        
        load_time = time.time() - start
        print(f"✅ Model loaded in {load_time:.2f}s")
        
        print(f"✅ Model type: {type(model).__name__}")
        print(f"✅ Tokenizer type: {type(tokenizer).__name__}")
        print(f"✅ Model has {model.num_parameters() / 1e6:.1f}M parameters")
        
        return True, load_time
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False, 0

def test_retriever():
    """Test retriever with sample query"""
    print("\n" + "="*60)
    print("  Testing Retriever")
    print("="*60)
    
    try:
        print("⏳ Testing context retrieval...")
        start = time.time()
        
        from rag.retriever import retrieve_context
        context = retrieve_context("What is diabetes?", k=1)
        
        retrieve_time = time.time() - start
        print(f"✅ Context retrieved in {retrieve_time:.3f}s")
        print(f"✅ Context length: {len(context[0])} characters")
        print(f"✅ Sample context: {context[0][:100]}...")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_generation():
    """Test answer generation"""
    print("\n" + "="*60)
    print("  Testing Answer Generation")
    print("="*60)
    
    try:
        print("⏳ Testing answer generation (this may take 5-30 seconds)...")
        start = time.time()
        
        from rag.generator import generate_answer
        answer = generate_answer("What is diabetes?")
        
        gen_time = time.time() - start
        print(f"✅ Answer generated in {gen_time:.2f}s")
        print(f"✅ Answer length: {len(answer)} characters")
        print(f"✅ Sample answer: {answer[:100]}...")
        
        return True, gen_time
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False, 0

def test_api_endpoints():
    """Test API endpoints"""
    print("\n" + "="*60)
    print("  Testing API Endpoints")
    print("="*60)
    
    try:
        import requests
        
        # Test status endpoint
        print("📡 Testing /status endpoint...")
        response = requests.get("http://localhost:8000/status", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Status endpoint working")
            print(f"   └─ Device: {data.get('device', 'Unknown')}")
            print(f"   └─ GPU Available: {data.get('gpu_available', False)}")
        else:
            print(f"❌ Status endpoint returned {response.status_code}")
            return False
        
        # Test predict endpoint
        print("\n📡 Testing /predict endpoint...")
        start = time.time()
        response = requests.post(
            "http://localhost:8000/predict",
            json={"prompt": "What is hypertension?"},
            timeout=60
        )
        api_time = time.time() - start
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Predict endpoint working")
            print(f"   └─ Response Time: {api_time:.2f}s")
            print(f"   └─ Device: {data.get('device', 'Unknown')}")
            print(f"   └─ Backend Time: {data.get('response_time_ms', 0)}ms")
            print(f"   └─ Answer Length: {len(data.get('response', ''))} chars")
        else:
            print(f"❌ Predict endpoint returned {response.status_code}")
            return False
        
        return True
        
    except Exception as e:
        print(f"⚠️  API not running: {e}")
        print(f"   └─ Start backend with: uvicorn api.app:app --reload")
        return False

def print_summary(results):
    """Print test summary"""
    print("\n" + "="*60)
    print("  Test Summary")
    print("="*60)
    
    tests = [
        ("Device Manager", results.get("device_manager", False)),
        ("Model Loading", results.get("model_loading", False)),
        ("Retriever", results.get("retriever", False)),
        ("Generation", results.get("generation", False)),
        ("API Endpoints", results.get("api", False)),
    ]
    
    passed = sum(1 for _, result in tests if result)
    total = len(tests)
    
    for name, result in tests:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status:8} {name}")
    
    print(f"\nResult: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready for use.")
        return True
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Check logs above.")
        return False

def main():
    """Run all tests"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*10 + "🧪 GPU/CPU Optimization Testing Suite" + " "*10 + "║")
    print("╚" + "="*58 + "╝")
    
    results = {}
    
    # Test device manager
    results["device_manager"] = test_device_manager()
    
    # Test model loading
    success, load_time = test_model_loading()
    results["model_loading"] = success
    
    # Test retriever
    results["retriever"] = test_retriever()
    
    # Test generation
    success, gen_time = test_generation()
    results["generation"] = success
    
    if success:
        print(f"\n⏱️  Performance Metrics:")
        print(f"   └─ Model Load Time: {load_time:.2f}s")
        print(f"   └─ Generation Time: {gen_time:.2f}s")
    
    # Test API if available
    results["api"] = test_api_endpoints()
    
    # Print summary
    success = print_summary(results)
    
    print("\n" + "="*60)
    print("  Next Steps")
    print("="*60)
    print("1. ✅ If all tests passed:")
    print("   - Your system is optimized and ready")
    print("   - Run UI: python ui/gradio_app.py")
    print("   - Start using the Medical QA Assistant")
    print("\n2. ❌ If API test failed:")
    print("   - Start backend: uvicorn api.app:app --reload")
    print("   - Run this script again")
    print("="*60 + "\n")
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
