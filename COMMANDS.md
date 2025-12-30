# ⚡ Quick Command Reference

## 🚀 Get Started (3 Steps)

### Step 1: Check System
```bash
python check_optimization.py
```

### Step 2: Start Backend (Terminal 1)
```bash
uvicorn api.app:app --reload --host 127.0.0.1 --port 8000
```

### Step 3: Start UI (Terminal 2)
```bash
python ui/gradio_app.py
```

Then open: **http://127.0.0.1:7860**

---

## 📊 Common Commands

| Task | Command |
|------|---------|
| Check GPU | `python check_optimization.py` |
| Start Backend | `uvicorn api.app:app --reload` |
| Start UI | `python ui/gradio_app.py` |
| Run Tests | `python run_tests.py` |
| Check Status | `curl http://localhost:8000/status` |
| View Logs | Check terminal output |

---

## 📍 URLs

| Service | URL |
|---------|-----|
| UI | http://127.0.0.1:7860 |
| API | http://localhost:8000 |
| API Docs | http://localhost:8000/docs |
| Status | http://localhost:8000/status |

---

## 🔗 Key Files

| File | Purpose |
|------|---------|
| `utils/device_manager.py` | Device detection |
| `inference/load_model.py` | Model loading |
| `rag/generator.py` | Answer generation |
| `rag/retriever.py` | Context retrieval |
| `api/app.py` | API server |
| `ui/gradio_app.py` | Web interface |

---

## 📚 Documentation

| Guide | File |
|-------|------|
| Quick Start | `QUICK_START.md` |
| Full Guide | `GPU_CPU_OPTIMIZATION.md` |
| Changes | `OPTIMIZATION_SUMMARY.md` |
| Summary | `IMPLEMENTATION_COMPLETE.md` |
| Changelog | `CHANGELOG.md` |

---

## ⚙️ Performance

### GPU Expected (with NVIDIA/AMD GPU)
```
First Response:  2-3 seconds (warmup)
Subsequent:      0.5-1.5 seconds (cached)
Optimization:    FP16 + 8-bit
```

### CPU Expected (no GPU)
```
First Response:  2-5 seconds (warmup)
Subsequent:      2-5 seconds (consistent)
Optimization:    FP32 + single-beam
```

---

## 🐛 Troubleshooting

| Issue | Fix |
|-------|-----|
| GPU not detected | `pip install torch --index-url https://download.pytorch.org/whl/cu118` |
| API won't start | Port 8000 in use, try 8001 |
| UI won't start | Port 7860 in use, try 7861 |
| Slow response | Run `check_optimization.py` to verify setup |
| Connection error | Ensure backend is running |

---

## 🔍 Example API Call

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is diabetes?"}'
```

Response includes device and timing:
```json
{
  "response": "...",
  "device": "GPU",
  "response_time_ms": 1234
}
```

---

## 📋 Startup Checklist

- [ ] Run `python check_optimization.py`
- [ ] See GPU detection message (or CPU message)
- [ ] Start backend with `uvicorn api.app:app --reload`
- [ ] Wait for "Application startup complete"
- [ ] Start UI with `python ui/gradio_app.py`
- [ ] Open http://127.0.0.1:7860 in browser
- [ ] Ask a question: "What is hypertension?"
- [ ] See response with device info and timing

---

## 🎯 Key Features

✅ **Auto GPU Detection** - No config needed  
✅ **Fast Response** - GPU: 0.5-1.5s, CPU: 2-5s  
✅ **Performance Display** - See device and timing  
✅ **Error Handling** - Graceful fallbacks  
✅ **Complete Docs** - Comprehensive guides  

---

## 💬 Example Queries

```
• What is diabetes?
• How is hypertension diagnosed?
• What are symptoms of hypertension?
• Treatment options for diabetes
• Risk factors for heart disease
```

---

## 📞 Support

**Setup Issues?**
1. Check `QUICK_START.md`
2. Run `check_optimization.py`
3. Review logs in terminal

**Performance Questions?**
1. See `GPU_CPU_OPTIMIZATION.md`
2. Check device in UI status
3. Monitor response times

**How it Works?**
1. Read `OPTIMIZATION_SUMMARY.md`
2. Check `utils/device_manager.py`
3. Review inline code comments

---

## ⏱️ Expected Timings

| Stage | GPU | CPU |
|-------|-----|-----|
| Model Load | 3-5s | 3-5s |
| Warmup | 2-3s | 2-5s |
| Context | 0.04s | 0.1s |
| Tokenize | 0.003s | 0.01s |
| Generate | 0.5-1s | 1-4s |
| **Total** | **1-2s** | **2-5s** |

---

## 🎉 All Done!

Your system is ready to use. Just run:

```bash
# Terminal 1
uvicorn api.app:app --reload

# Terminal 2
python ui/gradio_app.py
```

Then ask medical questions at: **http://127.0.0.1:7860** 🚀

---

**System Status**: ✅ Ready  
**GPU Support**: ✅ Auto-Detected  
**Performance**: ⚡⚡⚡ Optimized  
**Documentation**: ✅ Complete  
