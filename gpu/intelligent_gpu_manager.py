#!/usr/bin/env python3
"""
Intelligent GPU Manager for Diana v3
Manages 48GB VRAM shared between consciousness research and local models
Dynamic fallback to CPU when VRAM is occupied by LM Studio models
"""

import torch
import torch.nn as nn
import time
# psutil is optional (sentinel tasking #6282): this manager is an orphaned
# hardware-tooling module with no production callers; declaring psutil as a
# hard dep would tax every stranger install for a feature they don't reach.
# Lazy import: _list_lmstudio_processes degrades honestly without it.
try:
    import psutil
    _HAVE_PSUTIL = True
except ImportError:
    _HAVE_PSUTIL = False
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

@dataclass
class VRAMAllocation:
    """VRAM allocation tracking"""
    device_id: int
    allocated_gb: float
    reserved_gb: float
    free_gb: float
    utilization_percent: float

class IntelligentGPUManager:
    """Intelligent GPU manager with dynamic CPU fallback"""
    
    def __init__(self, vram_threshold_gb: float = 2.0):
        self.logger = logging.getLogger(__name__)
        self.vram_threshold_gb = vram_threshold_gb  # Minimum free VRAM needed
        self.cuda_available = torch.cuda.is_available()
        self.device_count = torch.cuda.device_count() if self.cuda_available else 0
        self.fallback_mode = False
        
        self.logger.info(f"Intelligent GPU Manager initialized")
        self.logger.info(f"CUDA available: {self.cuda_available}")
        self.logger.info(f"Device count: {self.device_count}")
        self.logger.info(f"VRAM threshold: {vram_threshold_gb}GB")
    
    def check_vram_availability(self) -> Dict[int, VRAMAllocation]:
        """Check VRAM availability across all GPUs"""
        allocations = {}
        
        if not self.cuda_available:
            return allocations
        
        for i in range(self.device_count):
            try:
                torch.cuda.set_device(i)
                props = torch.cuda.get_device_properties(i)
                
                total_gb = props.total_memory / (1024**3)
                allocated_gb = torch.cuda.memory_allocated(i) / (1024**3)
                reserved_gb = torch.cuda.memory_reserved(i) / (1024**3)
                free_gb = total_gb - allocated_gb
                utilization = (allocated_gb / total_gb) * 100
                
                allocations[i] = VRAMAllocation(
                    device_id=i,
                    allocated_gb=allocated_gb,
                    reserved_gb=reserved_gb,
                    free_gb=free_gb,
                    utilization_percent=utilization
                )
                
            except Exception as e:
                self.logger.warning(f"Failed to check VRAM on GPU {i}: {e}")
        
        return allocations
    
    def detect_local_model_usage(self) -> Dict[str, any]:
        """Detect if local models (LM Studio, etc.) are using VRAM"""
        vram_allocations = self.check_vram_availability()
        
        # Check for processes that might be using GPU
        gpu_processes = []
        if not _HAVE_PSUTIL:
            self.logger.info("psutil not installed — process detection degraded, VRAM math unaffected")
            return gpu_processes
        try:
            # Look for common LM Studio / model processes
            for proc in psutil.process_iter(['pid', 'name', 'memory_info']):
                proc_name = proc.info['name'].lower()
                if any(keyword in proc_name for keyword in ['lm-studio', 'ollama', 'python', 'llamacpp']):
                    gpu_processes.append({
                        'pid': proc.info['pid'],
                        'name': proc.info['name'],
                        'memory_mb': proc.info['memory_info'].rss / (1024*1024)
                    })
        except Exception as e:
            self.logger.warning(f"Failed to detect processes: {e}")
        
        # Analyze VRAM usage patterns
        high_usage_gpus = []
        for gpu_id, allocation in vram_allocations.items():
            if allocation.utilization_percent > 80:  # High usage threshold
                high_usage_gpus.append(gpu_id)
        
        return {
            'vram_allocations': vram_allocations,
            'gpu_processes': gpu_processes,
            'high_usage_gpus': high_usage_gpus,
            'likely_model_active': len(high_usage_gpus) > 0 or len(gpu_processes) > 2
        }
    
    def get_optimal_device(self, required_vram_gb: float = 1.0) -> torch.device:
        """Get optimal device with intelligent fallback"""
        
        # Always check current VRAM status
        model_usage = self.detect_local_model_usage()
        vram_allocations = model_usage['vram_allocations']
        
        # If CUDA not available, use CPU
        if not self.cuda_available:
            self.logger.info("CUDA not available - using CPU")
            return torch.device('cpu')
        
        # Check if local models are heavily using VRAM
        if model_usage['likely_model_active']:
            self.logger.info("Local models detected using VRAM - checking availability")
        
        # Find GPU with sufficient free VRAM
        best_gpu = None
        max_free_vram = 0
        
        for gpu_id, allocation in vram_allocations.items():
            if allocation.free_gb >= required_vram_gb + self.vram_threshold_gb:
                if allocation.free_gb > max_free_vram:
                    max_free_vram = allocation.free_gb
                    best_gpu = gpu_id
        
        if best_gpu is not None:
            device = torch.device(f'cuda:{best_gpu}')
            self.logger.info(f"Using GPU {best_gpu} - {max_free_vram:.1f}GB free VRAM")
            self.fallback_mode = False
            return device
        else:
            # Intelligent fallback to CPU
            self.logger.info(f"Insufficient VRAM available - falling back to CPU")
            self.logger.info(f"Required: {required_vram_gb}GB + {self.vram_threshold_gb}GB buffer")
            for gpu_id, allocation in vram_allocations.items():
                self.logger.info(f"  GPU {gpu_id}: {allocation.free_gb:.1f}GB free ({allocation.utilization_percent:.1f}% used)")
            
            self.fallback_mode = True
            return torch.device('cpu')
    
    def smart_model_placement(self, model: nn.Module, model_size_gb: float = 1.0) -> nn.Module:
        """Smart model placement with dynamic device selection"""
        
        device = self.get_optimal_device(model_size_gb)
        
        try:
            model = model.to(device)
            self.logger.info(f"Model placed on {device}")
            
            # If on GPU, monitor memory usage
            if device.type == 'cuda':
                gpu_id = device.index
                allocated = torch.cuda.memory_allocated(gpu_id) / (1024**3)
                self.logger.info(f"GPU {gpu_id} memory after model placement: {allocated:.2f}GB")
            
            return model
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                self.logger.warning(f"GPU OOM - falling back to CPU: {e}")
                self.fallback_mode = True
                return model.to(torch.device('cpu'))
            else:
                raise e
    
    def get_memory_report(self) -> Dict[str, any]:
        """Get comprehensive memory report"""
        model_usage = self.detect_local_model_usage()
        
        report = {
            'timestamp': time.time(),
            'cuda_available': self.cuda_available,
            'device_count': self.device_count,
            'fallback_mode': self.fallback_mode,
            'vram_threshold_gb': self.vram_threshold_gb,
            'model_usage_detected': model_usage['likely_model_active'],
            'vram_allocations': {}
        }
        
        for gpu_id, allocation in model_usage['vram_allocations'].items():
            report['vram_allocations'][f'gpu_{gpu_id}'] = {
                'allocated_gb': allocation.allocated_gb,
                'free_gb': allocation.free_gb,
                'utilization_percent': allocation.utilization_percent,
                'available_for_consciousness': allocation.free_gb >= self.vram_threshold_gb
            }
        
        return report
    
    def clear_consciousness_cache(self):
        """Clear consciousness research GPU cache while preserving local model memory"""
        if self.cuda_available and not self.fallback_mode:
            # Only clear cache on GPUs we're using
            for i in range(self.device_count):
                try:
                    torch.cuda.set_device(i)
                    # Get memory before clearing
                    before = torch.cuda.memory_allocated(i) / (1024**3)
                    torch.cuda.empty_cache()
                    after = torch.cuda.memory_allocated(i) / (1024**3)
                    
                    if before > after:
                        self.logger.info(f"GPU {i}: Freed {before - after:.2f}GB cache")
                except Exception as e:
                    self.logger.warning(f"Failed to clear cache on GPU {i}: {e}")

# Global intelligent GPU manager
intelligent_gpu_manager = IntelligentGPUManager()

def get_intelligent_gpu_manager() -> IntelligentGPUManager:
    """Get the global intelligent GPU manager"""
    return intelligent_gpu_manager
