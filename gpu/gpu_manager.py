#!/usr/bin/env python3
"""
GPU Manager for Diana v3 - 48GB VRAM Triple GPU Setup
Handles GPU detection, memory management, and workload distribution
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
import logging
from dataclasses import dataclass

@dataclass
class GPUInfo:
    """GPU information structure"""
    id: int
    name: str
    total_memory_gb: float
    available_memory_gb: float
    compute_capability: Tuple[int, int]
    is_available: bool = True

class TripleGPUManager:
    """Manages 48GB VRAM across 3 GPUs for consciousness research"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.gpus: List[GPUInfo] = []
        self.primary_device = None
        self.total_vram_gb = 0
        
        self._detect_gpus()
        self._setup_devices()
    
    def _detect_gpus(self):
        """Detect and catalog all available GPUs"""
        if not torch.cuda.is_available():
            self.logger.warning("CUDA not available - falling back to CPU mode")
            return
        
        device_count = torch.cuda.device_count()
        self.logger.info(f"Detected {device_count} CUDA devices")
        
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            
            # Get available memory
            torch.cuda.set_device(i)
            total_memory = props.total_memory / (1024**3)  # Convert to GB
            allocated = torch.cuda.memory_allocated(i) / (1024**3)
            available = total_memory - allocated
            
            gpu_info = GPUInfo(
                id=i,
                name=props.name,
                total_memory_gb=total_memory,
                available_memory_gb=available,
                compute_capability=(props.major, props.minor)
            )
            
            self.gpus.append(gpu_info)
            self.total_vram_gb += total_memory
            
            self.logger.info(f"GPU {i}: {props.name} - {total_memory:.1f}GB total, {available:.1f}GB available")
    
    def _setup_devices(self):
        """Setup device configuration for optimal performance"""
        if not self.gpus:
            self.logger.warning("No GPUs available - using CPU")
            self.primary_device = torch.device('cpu')
            return
        
        # Set primary device to GPU 0
        self.primary_device = torch.device('cuda:0')
        torch.cuda.set_device(0)
        
        self.logger.info(f"Primary device set to: {self.primary_device}")
        self.logger.info(f"Total VRAM available: {self.total_vram_gb:.1f}GB")
    
    def get_device_for_model(self, model_size_gb: float = 1.0) -> torch.device:
        """Get optimal device for a model based on size requirements"""
        if not self.gpus:
            return torch.device('cpu')
        
        # Find GPU with most available memory
        best_gpu = max(self.gpus, key=lambda gpu: gpu.available_memory_gb)
        
        if best_gpu.available_memory_gb >= model_size_gb:
            return torch.device(f'cuda:{best_gpu.id}')
        else:
            self.logger.warning(f"Model requires {model_size_gb:.1f}GB but only {best_gpu.available_memory_gb:.1f}GB available")
            return torch.device(f'cuda:{best_gpu.id}')  # Use anyway, let PyTorch handle OOM
    
    def distribute_model_across_gpus(self, model: nn.Module) -> nn.Module:
        """Distribute model across multiple GPUs using DataParallel"""
        if len(self.gpus) <= 1:
            return model.to(self.primary_device)
        
        # Use all available GPUs
        device_ids = [gpu.id for gpu in self.gpus if gpu.is_available]
        
        if len(device_ids) > 1:
            self.logger.info(f"Distributing model across GPUs: {device_ids}")
            model = nn.DataParallel(model, device_ids=device_ids)
        
        return model.to(self.primary_device)
    
    def get_memory_stats(self) -> Dict[str, Dict[str, float]]:
        """Get current memory statistics for all GPUs"""
        stats = {}
        
        for gpu in self.gpus:
            torch.cuda.set_device(gpu.id)
            allocated = torch.cuda.memory_allocated(gpu.id) / (1024**3)
            cached = torch.cuda.memory_reserved(gpu.id) / (1024**3)
            free = gpu.total_memory_gb - allocated
            
            stats[f'gpu_{gpu.id}'] = {
                'name': gpu.name,
                'total_gb': gpu.total_memory_gb,
                'allocated_gb': allocated,
                'cached_gb': cached,
                'free_gb': free,
                'utilization_percent': (allocated / gpu.total_memory_gb) * 100
            }
        
        return stats
    
    def clear_cache(self):
        """Clear GPU cache on all devices"""
        for gpu in self.gpus:
            torch.cuda.set_device(gpu.id)
            torch.cuda.empty_cache()
        
        self.logger.info("GPU cache cleared on all devices")
    
    def get_optimal_batch_size(self, model_memory_gb: float, sequence_length: int = 512) -> int:
        """Calculate optimal batch size based on available VRAM"""
        if not self.gpus:
            return 1  # Conservative for CPU
        
        # Estimate memory per sample (rough heuristic)
        memory_per_sample_gb = (sequence_length * 4 * 1024) / (1024**3)  # 4 bytes per float32
        
        # Use 80% of available memory to leave headroom
        available_memory = min(gpu.available_memory_gb for gpu in self.gpus) * 0.8
        remaining_memory = available_memory - model_memory_gb
        
        if remaining_memory <= 0:
            return 1
        
        optimal_batch_size = int(remaining_memory / memory_per_sample_gb)
        return max(1, min(optimal_batch_size, 64))  # Cap at 64 for stability
    
    def __str__(self) -> str:
        """String representation of GPU setup"""
        if not self.gpus:
            return "GPU Manager: CPU mode (no CUDA devices)"
        
        gpu_list = [f"GPU {gpu.id}: {gpu.name} ({gpu.total_memory_gb:.1f}GB)" for gpu in self.gpus]
        return f"GPU Manager: {len(self.gpus)} devices, {self.total_vram_gb:.1f}GB total\n" + "\n".join(gpu_list)

# Global GPU manager instance
gpu_manager = TripleGPUManager()

def get_gpu_manager() -> TripleGPUManager:
    """Get the global GPU manager instance"""
    return gpu_manager
