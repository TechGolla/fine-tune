# 🎯 LLaMA Fine-tuning Best Practices

This guide provides comprehensive best practices for fine-tuning LLaMA models effectively and efficiently.

## 📊 Dataset Preparation

### 1. Data Quality
- **Clean your data**: Remove duplicates, fix encoding issues, handle special characters
- **Consistent formatting**: Use standardized prompt templates across your dataset
- **Balanced examples**: Include diverse examples covering your target use cases
- **Size matters**: Aim for 1K-10K high-quality examples rather than 100K low-quality ones

```python
# Good example format
{
    "instruction": "Write a Python function to calculate fibonacci numbers",
    "input": "The function should handle edge cases for n <= 1",
    "output": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
}
```

### 2. Prompt Engineering
- **Clear instructions**: Make instructions specific and unambiguous
- **Context separation**: Clearly separate instruction, input, and output sections
- **Length optimization**: Keep prompts concise but informative (256-512 tokens ideal)
- **Template consistency**: Use the same template structure throughout your dataset

## 🔧 Training Configuration

### 1. LoRA Parameters

#### Rank (r) Selection
- **r=8**: For very large models (70B+) or limited compute
- **r=16**: Sweet spot for most cases (7B-13B models)
- **r=32**: For complex tasks requiring more expressiveness
- **r=64+**: Rarely needed, approach full fine-tuning territory

#### Alpha Scaling
- **Rule of thumb**: alpha = 2 × rank
- **Lower alpha**: More conservative updates, better stability
- **Higher alpha**: More aggressive updates, faster adaptation

```yaml
# Recommended LoRA configs by model size
small_models_7b:
  r: 16
  alpha: 32
  dropout: 0.1

medium_models_13b:
  r: 16
  alpha: 32
  dropout: 0.1

large_models_70b:
  r: 8
  alpha: 16
  dropout: 0.05
```

### 2. Training Hyperparameters

#### Learning Rate
- **Start with**: 2e-4 to 5e-4 for LoRA
- **Lower for larger models**: 1e-4 for 70B+ models
- **Higher for smaller tasks**: Up to 1e-3 for very specific domains

#### Batch Size and Gradient Accumulation
```python
# Effective batch size = batch_size × gradient_accumulation_steps
# Target effective batch size: 16-64

# For 8GB GPU
batch_size = 2
gradient_accumulation_steps = 8
# Effective batch size = 16

# For 24GB GPU
batch_size = 4
gradient_accumulation_steps = 4
# Effective batch size = 16
```

#### Epoch and Evaluation Strategy
- **Epochs**: Start with 1-3 epochs, more can lead to overfitting
- **Evaluation**: Every 10-20% of training steps
- **Early stopping**: Monitor eval loss, stop if no improvement for 2-3 evaluations

### 3. Memory Optimization

#### 4-bit Quantization Settings
```python
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",        # NormalFloat4 for better accuracy
    bnb_4bit_use_double_quant=True,   # Nested quantization for memory
)
```

#### Gradient Checkpointing
- **Always enable** for training: Trades compute for memory
- **Disable for inference**: Not needed and slows down generation

## 🚀 Hardware Optimization

### 1. GPU Memory Management

| GPU Model | VRAM | Recommended Model | Max Batch Size | Notes |
|-----------|------|-------------------|----------------|-------|
| RTX 3060 | 12GB | LLaMA 2-7B | 2 | Use 4-bit + grad checkpoint |
| RTX 3080 | 10GB | LLaMA 2-7B | 2 | Tight memory, reduce seq length |
| RTX 3090 | 24GB | LLaMA 2-7B/13B | 4 | Comfortable for most tasks |
| RTX 4090 | 24GB | LLaMA 2-13B | 4-6 | Best consumer option |
| A100 40GB | 40GB | LLaMA 2-13B/70B | 8+ | Production training |
| A100 80GB | 80GB | LLaMA 2-70B | 16+ | Large model training |

### 2. CUDA and Driver Optimization
```bash
# Check CUDA version
nvidia-smi

# Install matching PyTorch version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Set memory fraction (if needed)
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
```

## 📈 Monitoring and Evaluation

### 1. Training Metrics to Watch
- **Training Loss**: Should decrease steadily
- **Evaluation Loss**: Should track training loss without diverging
- **Learning Rate**: Verify warmup and decay schedules
- **Memory Usage**: Ensure no OOM errors

### 2. Quality Evaluation
```python
# Essential evaluation prompts
evaluation_prompts = [
    # Domain knowledge
    {"instruction": "Explain [domain concept]", "input": ""},
    
    # Reasoning
    {"instruction": "Solve this problem step by step", "input": "[problem]"},
    
    # Following instructions
    {"instruction": "Format this as a [format]", "input": "[content]"},
    
    # Code generation (if applicable)
    {"instruction": "Write a function to", "input": "[requirements]"},
]
```

### 3. Weights & Biases Integration
```python
# Track important metrics
wandb.log({
    "train_loss": train_loss,
    "eval_loss": eval_loss,
    "learning_rate": lr,
    "gpu_memory": torch.cuda.memory_allocated(),
    "tokens_per_second": tokens_per_sec,
})
```

## 🎛️ Advanced Techniques

### 1. Multi-GPU Training
```bash
# Data parallel training
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py \
    --dataset-path data/processed/dataset \
    --batch-size 2  # Per GPU

# Model parallel (for very large models)
python train.py \
    --dataset-path data/processed/dataset \
    --model-name meta-llama/Llama-2-70b-hf \
    --device-map auto
```

### 2. DeepSpeed Integration
```bash
# Install DeepSpeed
pip install deepspeed

# Use with ZeRO-2
python train.py \
    --dataset-path data/processed/dataset \
    --use-deepspeed \
    --deepspeed-config config/deepspeed_zero2.json
```

### 3. Custom Loss Functions
```python
# Focal loss for imbalanced datasets
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()
```

## 🔍 Troubleshooting Common Issues

### 1. Out of Memory (OOM)
```bash
# Solutions in order of preference:
# 1. Reduce batch size
python train.py --batch-size 1 --gradient-accumulation-steps 16

# 2. Reduce sequence length
python train.py --max-length 256

# 3. Use gradient checkpointing
python train.py --use-gradient-checkpointing

# 4. Use 4-bit quantization
python train.py --use-4bit

# 5. Reduce LoRA rank
python train.py --lora-r 8
```

### 2. Slow Training
```bash
# Check for bottlenecks:
# 1. Use multiple workers for data loading
python train.py --dataloader-num-workers 4

# 2. Pin memory
python train.py --dataloader-pin-memory

# 3. Use mixed precision
python train.py --fp16

# 4. Optimize batch size
python train.py --batch-size 8 --gradient-accumulation-steps 2
```

### 3. Poor Model Quality
```python
# Diagnostic steps:
# 1. Check data quality
python scripts/analyze_dataset.py --dataset-path data/processed/dataset

# 2. Reduce learning rate
python train.py --learning-rate 1e-4

# 3. Increase training data
python prepare_data.py --dataset multiple-sources --train-size 0.95

# 4. Adjust LoRA parameters
python train.py --lora-r 32 --lora-alpha 64
```

### 4. Model Not Learning
```yaml
# Check these factors:
training_issues:
  - learning_rate_too_low: "Increase to 2e-4 or higher"
  - dataset_too_small: "Need at least 1000 examples"
  - prompt_format_inconsistent: "Standardize templates"
  - evaluation_frequency: "Evaluate every 100-200 steps"
  - early_stopping: "Don't stop too early"
```

## 🏆 Production Deployment

### 1. Model Optimization for Inference
```python
# Merge LoRA weights for deployment
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(base_model_path)
model = PeftModel.from_pretrained(base_model, adapter_path)
merged_model = model.merge_and_unload()

# Save merged model
merged_model.save_pretrained("models/production/merged_model")
```

### 2. Quantization for Deployment
```python
# ONNX export for CPU inference
torch.onnx.export(model, dummy_input, "model.onnx")

# TensorRT optimization for GPU
import tensorrt as trt
# Convert to TensorRT format...

# Apple Silicon optimization
# Use CoreML tools for M1/M2 Macs
```

### 3. API Deployment
```python
# FastAPI example
from fastapi import FastAPI
from inference import LlamaInference

app = FastAPI()
model = LlamaInference(model_path="models/production/merged_model")

@app.post("/generate")
async def generate(prompt: str, max_tokens: int = 256):
    response = model.chat(prompt, max_new_tokens=max_tokens)
    return {"response": response}
```

## 📋 Checklist for Successful Fine-tuning

### Pre-training
- [ ] Dataset is clean and well-formatted
- [ ] Prompt templates are consistent
- [ ] Train/validation split is appropriate (90/10 or 95/5)
- [ ] Hardware requirements are met
- [ ] Dependencies are correctly installed

### During Training
- [ ] Training loss decreases steadily
- [ ] Evaluation loss follows training loss
- [ ] No memory errors or crashes
- [ ] Logging is working (W&B, TensorBoard)
- [ ] Checkpoints are being saved

### Post-training
- [ ] Model generates coherent responses
- [ ] Performance on evaluation set is satisfactory
- [ ] Model hasn't overfitted (eval loss not diverging)
- [ ] Inference speed is acceptable for use case
- [ ] Model is properly saved and can be reloaded

### Production Readiness
- [ ] Model is tested on unseen data
- [ ] Deployment infrastructure is ready
- [ ] Monitoring and logging are set up
- [ ] Fallback mechanisms are in place
- [ ] Performance benchmarks are established

## 📚 Additional Resources

### Research Papers
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)

### Useful Tools
- **Weights & Biases**: Experiment tracking
- **Hugging Face Hub**: Model and dataset hosting
- **Gradio**: Quick UI for model testing
- **VLLM**: High-performance inference server

### Community Resources
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [PyTorch Lightning](https://lightning.ai/) for advanced training loops

---

Remember: **Start simple, iterate quickly, and always validate your results!** 🚀