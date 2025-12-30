from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch
import os
import logging
import time
from utils.device_manager import device_manager

logger = logging.getLogger(__name__)

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH = os.path.abspath("model/finetuned")

def load_model():
    """Load model with GPU/CPU optimization"""
    load_start = time.time()
    
    device_manager.print_status()
    
    # Get optimal config from device manager
    config = device_manager.get_model_config()
    device = device_manager.get_device()
    device_type = device_manager.get_device_type()
    
    logger.info(f"⏳ Loading base model from {BASE_MODEL}...")
    
    try:
        # Prepare quantization config for 8-bit on GPU
        quantization_config = None
        load_in_8bit = False
        
        if device == "cuda" and config["load_in_8bit"]:
            try:
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                load_in_8bit = True
                logger.info("✅ Using 8-bit quantization")
            except Exception as e:
                logger.warning(f"⚠️  8-bit quantization not available: {e}. Using full precision.")
        
        # Load base model with optimal settings
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            device_map=config["device_map"],
            torch_dtype=config["torch_dtype"],
            quantization_config=quantization_config if load_in_8bit else None,
            trust_remote_code=True,
            attn_implementation="eager",  # Use eager attention (more compatible)
        )
        
        logger.info(f"✅ Base model loaded in {time.time() - load_start:.2f}s")
        
        # Load LoRA adapter
        logger.info("⏳ Loading LoRA adapter...")
        adapter_start = time.time()
        
        model = PeftModel.from_pretrained(
            base_model,
            ADAPTER_PATH
        )
        
        logger.info(f"✅ Adapter loaded in {time.time() - adapter_start:.2f}s")
        
        # Optimize for inference
        model.eval()
        
        if device == "cuda":
            logger.info("📊 Setting up GPU optimizations...")
            # Enable gradient checkpointing for memory efficiency
            model.gradient_checkpointing_enable()
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        tokenizer.pad_token = tokenizer.eos_token
        
        total_time = time.time() - load_start
        logger.info(f"✅ Model fully loaded on {device_type} in {total_time:.2f}s")
        
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        raise
