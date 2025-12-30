from fastapi import FastAPI
from pydantic import BaseModel
from inference.pipeline import medical_qa_pipeline
from utils.device_manager import device_manager
import time
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Medical RAG QA API")

# Print device configuration at startup
device_manager.print_status()

# Pre-load model at startup for faster inference
logger.info("\n⏳ Loading medical QA model (one-time initialization)...")
startup_start = time.time()
try:
    medical_qa_pipeline("test")  # Warm up the model
    load_time = time.time() - startup_start
    logger.info(f"✅ Model ready in {load_time:.2f}s on {device_manager.get_device_type()}")
except Exception as e:
    logger.warning(f"⚠️ Warmup error (non-critical): {e}")

class Query(BaseModel):
    prompt: str

@app.post("/predict")
def predict(query: Query):
    """Process medical QA query with performance tracking"""
    request_start = time.time()
    
    logger.info(f"📤 Received query: {query.prompt[:50]}...")
    response = medical_qa_pipeline(query.prompt)
    
    request_time = time.time() - request_start
    logger.info(f"✅ Response sent in {request_time:.2f}s")
    
    return {
        "response": response,
        "device": device_manager.get_device_type(),
        "response_time_ms": round(request_time * 1000, 2)
    }

@app.get("/status")
def status():
    """Get API and device status"""
    return {
        "status": "running",
        "device": device_manager.get_device_type(),
        "gpu_available": device_manager.is_gpu_available(),
        "gpu_name": device_manager.get_device_type() == "GPU" and torch.cuda.get_device_name(0) or "N/A"
    }

if __name__ == "__main__":
    import uvicorn
    import torch
    uvicorn.run(app, host="127.0.0.1", port=8000)
