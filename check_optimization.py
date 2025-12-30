#!/usr/bin/env python3
"""
Performance Optimization Check Script
Verifies GPU/CPU setup and shows optimization status
"""

import torch
import sys
import subprocess
from pathlib import Path

def print_section(title):
    """Print formatted section header"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def check_pytorch():
    """Check PyTorch installation and GPU support"""
    print_section("PyTorch Configuration")
    print(f"✅ PyTorch Version: {torch.__version__}")
    print(f"✅ CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"✅ CUDA Device Count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / 1e9
            print(f"   └─ Device {i}: {props.name} ({memory_gb:.2f} GB)")
    else:
        print("⚠️  No GPU detected - will use CPU")

def check_dependencies():
    """Check required packages"""
    print_section("Dependencies Check")
    
    required_packages = [
        "transformers",
        "peft",
        "sentence_transformers",
        "faiss",
        "fastapi",
        "gradio",
    ]
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package:25} Installed")
        except ImportError:
            print(f"❌ {package:25} Missing - Install with: pip install {package}")

def check_model_files():
    """Check if model files exist"""
    print_section("Model Files")
    
    model_path = Path("model/finetuned")
    faiss_path = Path("vectorstore/faiss_index")
    
    if model_path.exists():
        files = list(model_path.glob("*"))
        print(f"✅ Model directory found: {model_path}")
        print(f"   └─ {len(files)} files present")
    else:
        print(f"❌ Model directory missing: {model_path}")
    
    if faiss_path.exists():
        index_file = faiss_path / "index.faiss"
        texts_file = faiss_path / "texts.json"
        print(f"✅ FAISS index found: {faiss_path}")
        if index_file.exists():
            print(f"   └─ index.faiss: {index_file.stat().st_size / 1e6:.2f} MB")
        if texts_file.exists():
            print(f"   └─ texts.json: {texts_file.stat().st_size / 1e6:.2f} MB")
    else:
        print(f"❌ FAISS index missing: {faiss_path}")

def check_device_manager():
    """Check if device manager works"""
    print_section("Device Manager Status")
    
    try:
        from utils.device_manager import device_manager
        
        device = device_manager.get_device()
        device_type = device_manager.get_device_type()
        is_gpu = device_manager.is_gpu_available()
        
        print(f"✅ Device: {device_type}")
        print(f"✅ GPU Available: {is_gpu}")
        
        config = device_manager.get_model_config()
        print(f"✅ Load in 8-bit: {config['load_in_8bit']}")
        print(f"✅ Data Type: {config['torch_dtype']}")
        
        inf_config = device_manager.get_inference_config()
        print(f"✅ Max New Tokens: {inf_config['max_new_tokens']}")
        print(f"✅ Num Beams: {inf_config['num_beams']}")
        
    except Exception as e:
        print(f"❌ Device Manager Error: {e}")

def check_api_endpoint():
    """Check if API is running"""
    print_section("API Endpoint Status")
    
    try:
        import requests
        response = requests.get("http://localhost:8000/status", timeout=2)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ API is running")
            print(f"   └─ Device: {data.get('device', 'Unknown')}")
            print(f"   └─ GPU Available: {data.get('gpu_available', False)}")
        else:
            print(f"❌ API returned: {response.status_code}")
    except Exception as e:
        print(f"⚠️  API not running: {e}")
        print(f"   └─ Start with: uvicorn api.app:app --reload")

def print_optimization_summary():
    """Print optimization summary"""
    print_section("Optimization Summary")
    
    if torch.cuda.is_available():
        print("🎯 GPU OPTIMIZATION ENABLED")
        print("   Features:")
        print("   • Half-precision (FP16) inference")
        print("   • 8-bit quantization")
        print("   • GPU-accelerated FAISS search")
        print("   • Parallel processing support")
        print("\n   Expected Performance:")
        print("   • Response Time: 0.5-1.5 seconds")
        print("   • Throughput: Multiple concurrent requests")
    else:
        print("💻 CPU OPTIMIZATION ENABLED")
        print("   Features:")
        print("   • Full precision (FP32) inference")
        print("   • Single-beam search")
        print("   • Optimized tokenization")
        print("   • Memory-efficient loading")
        print("\n   Expected Performance:")
        print("   • Response Time: 2-5 seconds")
        print("   • Throughput: Sequential processing")
    
    print("\n📚 For more details, see: GPU_CPU_OPTIMIZATION.md")

def main():
    """Run all checks"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*15 + "🚀 Performance Optimization Check" + " "*10 + "║")
    print("╚" + "="*58 + "╝")
    
    check_pytorch()
    check_dependencies()
    check_model_files()
    check_device_manager()
    check_api_endpoint()
    print_optimization_summary()
    
    print("\n" + "="*60)
    print("  Quick Start Commands")
    print("="*60)
    print("1. Start Backend:    uvicorn api.app:app --reload")
    print("2. Start UI:         python ui/gradio_app.py")
    print("3. View Logs:        Check console output for timing info")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
