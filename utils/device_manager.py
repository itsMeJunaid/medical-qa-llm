"""
Device Manager for GPU/CPU optimization
Automatically detects and configures optimal device settings
"""
import torch
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


class DeviceManager:
    """Manages device allocation and optimization for inference"""
    
    _instance = None
    _device = None
    _device_type = None
    _memory_efficient = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DeviceManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._device is None:
            self._detect_device()
    
    @staticmethod
    def _detect_device() -> None:
        """Detect and configure optimal device"""
        # Check CUDA availability
        if torch.cuda.is_available():
            DeviceManager._device = "cuda"
            DeviceManager._device_type = "GPU"
            DeviceManager._memory_efficient = torch.cuda.get_device_properties(0).total_memory < 4e9
            
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            
            logger.info(f"✅ GPU DETECTED: {gpu_name}")
            logger.info(f"📊 GPU Memory: {gpu_memory:.2f} GB")
            
            if DeviceManager._memory_efficient:
                logger.warning("⚠️  Low GPU memory detected. Using optimized settings.")
        else:
            DeviceManager._device = "cpu"
            DeviceManager._device_type = "CPU"
            DeviceManager._memory_efficient = True
            logger.info("⚠️  GPU not available. Using CPU for inference.")
            logger.info("💡 TIP: GPU would significantly speed up inference!")
    
    @classmethod
    def get_device(cls) -> str:
        """Get the configured device (cuda/cpu)"""
        if cls._device is None:
            instance = cls()
        return cls._device
    
    @classmethod
    def get_device_type(cls) -> str:
        """Get device type as string (GPU/CPU)"""
        if cls._device_type is None:
            instance = cls()
        return cls._device_type
    
    @classmethod
    def is_gpu_available(cls) -> bool:
        """Check if GPU is available"""
        return cls.get_device() == "cuda"
    
    @classmethod
    def get_model_config(cls) -> dict:
        """Get optimal model loading configuration"""
        if cls.is_gpu_available():
            # GPU configuration
            return {
                "device_map": "auto",
                "torch_dtype": torch.float16,  # Use half precision on GPU
                "load_in_8bit": True,  # Quantize for speed
                "load_in_4bit": False,  # Use 8-bit for faster computation
            }
        else:
            # CPU configuration
            return {
                "device_map": "cpu",
                "torch_dtype": torch.float32,  # Full precision on CPU
                "load_in_8bit": False,
                "load_in_4bit": False,
            }
    
    @classmethod
    def get_inference_config(cls) -> dict:
        """Get optimal inference generation config"""
        if cls.is_gpu_available():
            return {
                "max_new_tokens": 50,
                "do_sample": False,
                "num_beams": 2,
                "temperature": 0.1,
                "early_stopping": True,
                "use_cache": True,  # Essential for GPU speed
                "pad_token_id": None,  # Set later
                "eos_token_id": None,  # Set later
            }
        else:
            return {
                "max_new_tokens": 40,
                "do_sample": False,
                "num_beams": 1,  # Single beam on CPU for speed
                "temperature": 0.1,
                "early_stopping": True,
                "use_cache": True,
                "pad_token_id": None,  # Set later
                "eos_token_id": None,  # Set later
            }
    
    @classmethod
    def print_status(cls) -> None:
        """Print device and optimization status"""
        device = cls.get_device_type()
        print(f"\n{'='*50}")
        print(f"🖥️  Device Configuration")
        print(f"{'='*50}")
        print(f"Device: {device}")
        print(f"Using GPU: {cls.is_gpu_available()}")
        if cls.is_gpu_available():
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"Memory Efficient Mode: {cls._memory_efficient}")
        print(f"{'='*50}\n")


# Singleton instance
device_manager = DeviceManager()
