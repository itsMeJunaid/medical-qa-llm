# ⚡ Quick Reference - GPU/CPU Optimization

## 🚀 Start Here

### **Step 1: Verify GPU Setup**
```bash
python check_optimization.py
```

### **Step 2: Start Backend**
```bash
uvicorn api.app:app --reload --host 127.0.0.1 --port 8000
```
✅ Backend auto-detects GPU/CPU  
✅ Shows device configuration  
✅ Pre-warms model for fast first response  

### **Step 3: Start UI**
```bash
python ui/gradio_app.py
```
✅ Shows device status  
✅ Displays response times  
✅ GPU optimization enabled automatically  

---

## 📊 Performance Expectations

### **With GPU** 🎮
```
Response Time: 0.5-1.5 seconds
Device: NVIDIA/AMD/Intel GPU
Optimization: FP16 + 8-bit
Memory: Efficient (quantized)
```

### **Without GPU** 💻
```
Response Time: 2-5 seconds
Device: CPU
Optimization: FP32 + Single-beam
Memory: Full precision
```

---

## 🔍 Check Device Status

### **In Backend Logs**
Look for at startup:
```
==================================================
🖥️  Device Configuration
==================================================
Device: GPU          (or CPU)
Using GPU: True      (or False)
GPU Name: [GPU Name] (if available)
GPU Memory: X.XX GB  (if available)
==================================================
```

### **In UI**
- Status banner at top shows device
- Each response shows device type
- Response metrics show processing time

### **From Code**
```python
from utils.device_manager import device_manager

# Check device
device = device_manager.get_device()  # "cuda" or "cpu"
is_gpu = device_manager.is_gpu_available()  # True/False

# Print status
device_manager.print_status()
```

---

## ⚡ Performance Tips

✅ **GPU Users**
- First response may take 2-3 seconds (model warmup)
- Subsequent responses are faster (cached)
- Can handle multiple concurrent requests
- Higher quality with num_beams=2

✅ **CPU Users**
- Steady performance (no warmup)
- Single-beam search for speed
- Lower latency than GPU startup
- Accurate but slower (2-5 seconds)

✅ **General**
- Keep context retrieval to top-1 match (faster)
- Pre-loaded model at startup (batch requests fast)
- Logging shows detailed timing breakdown
- Monitor GPU memory if limited

---

## 📁 Key Files

**New Files**
- `utils/device_manager.py` - Device management
- `check_optimization.py` - System verification
- `GPU_CPU_OPTIMIZATION.md` - Detailed guide
- `OPTIMIZATION_SUMMARY.md` - Implementation details

**Modified Files**
- `inference/load_model.py` - GPU-aware loading
- `rag/generator.py` - Optimized generation
- `rag/retriever.py` - GPU vector search
- `api/app.py` - Performance tracking
- `ui/gradio_app.py` - Device status display

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| GPU not detected | `pip install torch --index-url https://download.pytorch.org/whl/cu118` |
| Slow response | Run `check_optimization.py` and verify GPU usage |
| Out of memory | Reduce `max_new_tokens` or use CPU |
| API connection error | Ensure backend is running on port 8000 |
| UI won't start | Check port 7860 is available |

---

## 📈 Response Metrics Display

**UI shows:**
- ⏱️ Total response time (seconds)
- 🖥️ Device used (GPU/CPU)
- 📝 Answer length (characters)
- 🚀 Backend processing time (milliseconds)

**Example:**
```
Response Metrics
- Total Response Time: 1.23s
- Device: GPU
- Answer Length: 456 characters
- Backend Processing: 1150ms
```

---

## 🎯 Optimization Details

### **GPU Mode (Automatic)**
- ✅ Half-Precision (FP16) - Faster
- ✅ 8-bit Quantization - Memory efficient
- ✅ CUDA Acceleration - Native GPU speed
- ✅ use_cache=True - Reduced computation
- ✅ num_beams=2 - Better quality
- ✅ GPU FAISS - Faster search

### **CPU Mode (Automatic)**
- ✅ Full Precision (FP32) - Accurate
- ✅ Single-beam - Speed optimized
- ✅ use_cache=True - Still optimized
- ✅ Efficient loading - Memory aware
- ✅ Fallback safe - No errors

---

## 🔄 System Flow

```
User Query
    ↓
Retriever (GPU or CPU)
    ├─ Search FAISS index
    └─ Get context (0.04s)
    ↓
Tokenizer (GPU or CPU)
    └─ Prepare input (0.003s)
    ↓
Generator (GPU or CPU)
    ├─ Generate response
    └─ (0.5-5s depending on device)
    ↓
Response to UI
    └─ With timing metrics
```

---

## 💾 Requirements (No Changes Needed)

Existing `requirements.txt` supports:
- ✅ GPU inference
- ✅ CPU fallback
- ✅ Quantization
- ✅ FAISS search
- ✅ All optimizations

No new packages to install! 🎉

---

## 📚 For More Details

- **Full Guide**: See `GPU_CPU_OPTIMIZATION.md`
- **Implementation**: See `OPTIMIZATION_SUMMARY.md`
- **Device Manager**: See `utils/device_manager.py`
- **System Check**: Run `python check_optimization.py`

---

## ✨ Quick Commands

```bash
# Check system setup
python check_optimization.py

# Start backend (Terminal 1)
uvicorn api.app:app --reload --host 127.0.0.1 --port 8000

# Start UI (Terminal 2)
python ui/gradio_app.py

# Monitor logs in Terminal 1 for timing details
# (Watch for device type and response times)
```

---

**GPU Support**: ✅ Auto-detected  
**CPU Fallback**: ✅ Optimized  
**Performance**: ⚡⚡⚡ Maximum  
**Setup Time**: 2 minutes  

**Ready to go! 🚀**
