# 🔧 Troubleshooting Guide

This guide helps you diagnose and solve common issues when fine-tuning LLaMA models.

## 🚨 Common Error Messages

### 1. CUDA Out of Memory (OOM)

#### Error Message:
```
RuntimeError: CUDA out of memory. Tried to allocate X.XX GiB (GPU 0; Y.YY GiB total capacity)
```

#### Solutions:
```bash
# Immediate fixes (try in order):

# 1. Reduce batch size
python train.py --batch-size 1 --gradient-accumulation-steps 16

# 2. Reduce sequence length
python train.py --max-length 256

# 3. Enable gradient checkpointing
python train.py --use-gradient-checkpointing

# 4. Use 4-bit quantization
python train.py --use-4bit

# 5. Reduce LoRA rank
python train.py --lora-r 8 --lora-alpha 16

# 6. Use smaller model
python train.py --model-name meta-llama/Llama-2-7b-hf  # instead of 13b
```

#### Memory Estimation:
```python
# Rough memory requirements for LLaMA models:
models = {
    "7B": {"fp16": "14GB", "4bit": "4-6GB"},
    "13B": {"fp16": "26GB", "4bit": "8-10GB"},
    "70B": {"fp16": "140GB", "4bit": "35-40GB"}
}
```

### 2. Model Loading Errors

#### Error: Access Denied
```
401 Client Error: Unauthorized for url: https://huggingface.co/...
```

**Solution:**
```bash
# Login to Hugging Face
huggingface-cli login
# Enter your access token when prompted

# Or set environment variable
export HUGGINGFACE_HUB_TOKEN="your_token_here"
```

#### Error: Model Not Found
```
OSError: meta-llama/Llama-2-7b-hf does not appear to be a valid repository name
```

**Solutions:**
1. Check model name spelling
2. Ensure you have access to gated models
3. Request access at: https://huggingface.co/meta-llama/Llama-2-7b-hf

### 3. Dataset Loading Issues

#### Error: Dataset Not Found
```
FileNotFoundError: [Errno 2] No such file or directory: 'data/processed/dataset'
```

**Solution:**
```bash
# Make sure to prepare dataset first
python prepare_data.py --dataset tatsu-lab/alpaca --output-name alpaca_processed

# Check if dataset exists
ls -la data/processed/
```

#### Error: Empty Dataset
```
ValueError: Dataset is empty after filtering
```

**Solutions:**
```python
# Check original dataset size
python -c "
from datasets import load_dataset
ds = load_dataset('tatsu-lab/alpaca')
print(f'Dataset size: {len(ds[\"train\"])}')
"

# Reduce filtering criteria
python prepare_data.py --min-length 5 --max-length 2048
```

### 4. Training Issues

#### Error: NaN Loss
```
Warning: Training loss became NaN at step X
```

**Solutions:**
```bash
# 1. Reduce learning rate
python train.py --learning-rate 1e-4

# 2. Add gradient clipping
python train.py --max-grad-norm 1.0

# 3. Use mixed precision carefully
python train.py --fp16 --gradient-checkpointing

# 4. Check for data corruption
python scripts/validate_dataset.py --dataset-path data/processed/dataset
```

#### Error: Very Slow Training
```bash
# Diagnostic commands:

# Check GPU utilization
nvidia-smi -l 1

# Check if using GPU
python -c "import torch; print(torch.cuda.is_available())"

# Monitor training speed
python train.py --logging-steps 1  # Log every step temporarily
```

**Solutions:**
```bash
# 1. Increase batch size (if memory allows)
python train.py --batch-size 8

# 2. Use multiple data loading workers
python train.py --dataloader-num-workers 4

# 3. Pin memory
python train.py --dataloader-pin-memory

# 4. Use faster data format
# Convert dataset to Arrow format for faster loading
```

### 5. Inference Problems

#### Error: Model Generation Loops
```python
# Output keeps repeating the same tokens
response = "The answer is the answer is the answer is..."
```

**Solutions:**
```python
# 1. Add repetition penalty
python inference.py --repetition-penalty 1.1

# 2. Use different sampling parameters
python inference.py --temperature 0.7 --top-p 0.9 --top-k 50

# 3. Set max tokens limit
python inference.py --max-tokens 256

# 4. Check for proper EOS token
tokenizer = AutoTokenizer.from_pretrained(model_path)
print(f"EOS token: {tokenizer.eos_token}")
print(f"Pad token: {tokenizer.pad_token}")
```

#### Error: Poor Quality Responses
```bash
# Diagnostic steps:

# 1. Test with base model first
python inference.py --model-path meta-llama/Llama-2-7b-hf --instruction "Explain gravity"

# 2. Compare with fine-tuned model
python inference.py --model-path meta-llama/Llama-2-7b-hf --adapter-path models/finetuned/model --instruction "Explain gravity"

# 3. Check training metrics
python scripts/analyze_training_logs.py --log-dir logs/
```

## 🔍 Diagnostic Tools

### 1. System Information Script
```python
# save as scripts/check_system.py
import torch
import transformers
import datasets
import peft
import bitsandbytes
import platform

def check_system():
    print("🔍 System Diagnostic Report")
    print("=" * 40)
    
    # Python and OS
    print(f"Python: {platform.python_version()}")
    print(f"OS: {platform.system()} {platform.release()}")
    
    # GPU Information
    print(f"\n🖥️ GPU Information:")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
    else:
        print("  No CUDA GPUs available")
    
    # Package versions
    print(f"\n📦 Package Versions:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  Transformers: {transformers.__version__}")
    print(f"  Datasets: {datasets.__version__}")
    print(f"  PEFT: {peft.__version__}")
    print(f"  BitsAndBytes: {bitsandbytes.__version__}")
    
    # CUDA version
    if torch.cuda.is_available():
        print(f"  CUDA: {torch.version.cuda}")
        print(f"  cuDNN: {torch.backends.cudnn.version()}")

if __name__ == "__main__":
    check_system()
```

### 2. Memory Monitor
```python
# save as scripts/monitor_memory.py
import torch
import psutil
import time

def monitor_memory():
    print("📊 Memory Usage Monitor")
    print("Press Ctrl+C to stop")
    
    try:
        while True:
            # GPU memory
            if torch.cuda.is_available():
                gpu_mem = torch.cuda.memory_allocated() / 1e9
                gpu_max = torch.cuda.max_memory_allocated() / 1e9
                gpu_cached = torch.cuda.memory_reserved() / 1e9
                
                print(f"GPU Memory: {gpu_mem:.1f}GB / {gpu_cached:.1f}GB (max: {gpu_max:.1f}GB)")
            
            # System memory
            sys_mem = psutil.virtual_memory()
            print(f"System Memory: {sys_mem.used/1e9:.1f}GB / {sys_mem.total/1e9:.1f}GB ({sys_mem.percent:.1f}%)")
            
            time.sleep(5)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped")

if __name__ == "__main__":
    monitor_memory()
```

### 3. Dataset Validator
```python
# save as scripts/validate_dataset.py
import json
import argparse
from pathlib import Path
from datasets import load_from_disk

def validate_dataset(dataset_path):
    print(f"🔍 Validating dataset: {dataset_path}")
    
    try:
        dataset = load_from_disk(dataset_path)
        
        print(f"✅ Dataset loaded successfully")
        print(f"  Train samples: {len(dataset['train'])}")
        print(f"  Test samples: {len(dataset['test'])}")
        
        # Check sample structure
        sample = dataset['train'][0]
        print(f"\n📋 Sample structure:")
        for key, value in sample.items():
            print(f"  {key}: {type(value).__name__}")
            if isinstance(value, (str, list)) and len(str(value)) > 100:
                print(f"    Length: {len(str(value))}")
        
        # Check for common issues
        issues = []
        
        # Check for empty inputs
        empty_inputs = sum(1 for x in dataset['train'] if not x.get('input_ids'))
        if empty_inputs > 0:
            issues.append(f"Found {empty_inputs} samples with empty input_ids")
        
        # Check for very long sequences
        if 'input_ids' in sample:
            max_length = max(len(x['input_ids']) for x in dataset['train'][:100])
            if max_length > 2048:
                issues.append(f"Found sequences longer than 2048 tokens (max: {max_length})")
        
        if issues:
            print(f"\n⚠️ Issues found:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print(f"\n✅ No issues detected")
            
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", required=True)
    args = parser.parse_args()
    
    validate_dataset(args.dataset_path)
```

## 🛠️ Hardware-Specific Issues

### 1. Windows-Specific

#### Error: BitsAndBytes Not Working
```
ImportError: cannot import name 'functional' from 'bitsandbytes'
```

**Solution:**
```bash
# Install Windows-compatible version
pip uninstall bitsandbytes
pip install bitsandbytes-windows
```

#### Error: Long Path Issues
```
FileNotFoundError: [WinError 206] The filename or extension is too long
```

**Solution:**
```bash
# Enable long paths in Windows
# Run as administrator:
# New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD

# Or use shorter paths
python train.py --output-dir models/ft
```

### 2. macOS-Specific

#### Error: MPS Not Available
```
RuntimeError: MPS backend is not available
```

**Solution:**
```bash
# Use CPU for older Macs
python train.py --device cpu

# For M1/M2 Macs, install MPS-compatible PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 3. Linux-Specific

#### Error: Permission Denied
```
PermissionError: [Errno 13] Permission denied: '/cache/huggingface'
```

**Solution:**
```bash
# Set cache directory
export HF_HOME=$HOME/.cache/huggingface
export TRANSFORMERS_CACHE=$HOME/.cache/transformers

# Or create with proper permissions
sudo mkdir -p /cache/huggingface
sudo chown -R $USER:$USER /cache/huggingface
```

## 🔄 Recovery Procedures

### 1. Resume Interrupted Training
```bash
# If training was interrupted, resume from checkpoint
python train.py \
    --model-name meta-llama/Llama-2-7b-hf \
    --dataset-path data/processed/alpaca_processed \
    --resume-from-checkpoint models/finetuned/checkpoint-500

# Check for available checkpoints
ls models/finetuned/*/checkpoint-*
```

### 2. Recover from Corrupted Model
```bash
# If model checkpoint is corrupted, use earlier checkpoint
python train.py \
    --resume-from-checkpoint models/finetuned/checkpoint-400  # Use earlier checkpoint

# Or restart training with lower learning rate
python train.py \
    --learning-rate 1e-5 \
    --num-epochs 1  # Continue from where it failed
```

### 3. Fix Dataset Issues
```bash
# Re-prepare dataset with different parameters
python prepare_data.py \
    --dataset tatsu-lab/alpaca \
    --max-length 256 \
    --train-size 0.95 \
    --output-name alpaca_fixed

# Validate before training
python scripts/validate_dataset.py --dataset-path data/processed/alpaca_fixed
```

## 📞 Getting Help

### 1. Log Collection
```bash
# Collect system information
python scripts/check_system.py > system_info.txt

# Collect training logs
cp -r logs/ debug_logs/
cp config/*.yaml debug_logs/

# Create issue with:
# - Error message
# - System info
# - Training configuration
# - Steps to reproduce
```

### 2. Community Resources
- **Hugging Face Forums**: https://discuss.huggingface.co/
- **GitHub Issues**: Repository-specific issues
- **Discord/Slack**: Real-time help from community
- **Stack Overflow**: Tag with `transformers`, `pytorch`, `llama`

### 3. Professional Support
- **Hugging Face Expert Support**: For production deployments
- **NVIDIA Developer Forums**: For GPU-specific issues
- **Cloud Provider Support**: For cloud deployment issues

## ✅ Prevention Checklist

### Before Training
- [ ] Test system setup with `scripts/check_system.py`
- [ ] Validate dataset with `scripts/validate_dataset.py`
- [ ] Start with small test run (10 steps)
- [ ] Monitor memory usage during test run

### During Training
- [ ] Monitor GPU memory usage
- [ ] Check training logs for anomalies
- [ ] Validate checkpoints periodically
- [ ] Keep backups of working configurations

### After Training
- [ ] Test inference before deployment
- [ ] Benchmark performance vs. base model
- [ ] Save model export for production
- [ ] Document successful configuration

---

Remember: **Most issues are resolved by starting simple and gradually increasing complexity!** 🎯