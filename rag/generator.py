import torch
import time
import logging
from inference.load_model import load_model
from rag.retriever import retrieve_context
from rag.prompt_builder import build_prompt
from utils.device_manager import device_manager

logger = logging.getLogger(__name__)

# Load model once at module import time
logger.info("📦 Initializing medical QA pipeline...")
model, tokenizer = load_model()
device = device_manager.get_device()
inference_config = device_manager.get_inference_config()

def generate_answer(question: str) -> str:
    """Generate medical answer with GPU/CPU optimization"""
    generation_start = time.time()
    
    # 🔍 Retrieve context efficiently
    context_start = time.time()
    contexts = retrieve_context(question, k=1)  # Use single best match for speed
    context_time = time.time() - context_start
    logger.debug(f"Context retrieval: {context_time:.3f}s")
    
    # 📝 Build prompt
    prompt = build_prompt(question, contexts)
    
    # 💬 Tokenize input
    tokenize_start = time.time()
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding=False,  # No padding for speed
    ).to(device)
    tokenize_time = time.time() - tokenize_start
    logger.debug(f"Tokenization: {tokenize_time:.3f}s")
    
    # ⚡ Generate response with GPU optimizations
    gen_start = time.time()
    with torch.no_grad():
        # Use GPU-optimized generation
        output = model.generate(
            **inputs,
            max_new_tokens=inference_config["max_new_tokens"],
            min_new_tokens=8,
            temperature=inference_config["temperature"],
            do_sample=inference_config["do_sample"],
            num_beams=inference_config["num_beams"],
            top_p=0.95,
            repetition_penalty=1.2,
            early_stopping=inference_config["early_stopping"],
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=inference_config["use_cache"],
        )
    
    gen_time = time.time() - gen_start
    logger.debug(f"Generation: {gen_time:.3f}s")
    
    # 📤 Decode output
    full_response = tokenizer.decode(output[0], skip_special_tokens=True)
    
    # Extract only the answer part after "Answer:"
    if "Answer:" in full_response:
        answer = full_response.split("Answer:")[-1].strip()
    else:
        answer = full_response.strip()
    
    total_time = time.time() - generation_start
    logger.info(f"✅ Answer generated in {total_time:.2f}s ({device_manager.get_device_type()})")
    
    return answer
