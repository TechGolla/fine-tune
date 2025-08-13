# 🦙 LLaMA Fine-tuning with LoRA

A complete, production-ready framework for fine-tuning LLaMA models using LoRA (Low-Rank Adaptation) with support for consumer GPUs through 4-bit quantization.

## 🌟 Features

- **Memory Efficient**: 4-bit quantization enables fine-tuning on consumer GPUs (8-12GB VRAM)
- **LoRA Integration**: Efficient fine-tuning with minimal parameter overhead
- **Production Ready**: Comprehensive logging, monitoring, and configuration management
- **Multiple Datasets**: Support for Alpaca, Dolly, Code datasets, and custom formats
- **Interactive Inference**: Built-in chat interface for testing fine-tuned models
- **Cross-Platform**: Works on Linux, macOS, and Windows

## 📁 Project Structure

```
fine-tune/
├── data/                     # Dataset storage
│   ├── raw/                  # Original datasets
│   └── processed/            # Tokenized and formatted datasets
├── models/                   # Model storage
│   ├── base/                 # Base model cache
│   └── finetuned/           # Fine-tuned model outputs
├── config/                   # Configuration files
│   ├── training_config.yaml # Training parameters
│   ├── models.yaml          # Model configurations
│   └── datasets.yaml        # Dataset configurations
├── scripts/                  # Utility scripts
├── logs/                     # Training logs
├── examples/                 # Example usage
├── docs/                     # Documentation
├── notebooks/               # Jupyter notebooks
├── prepare_data.py          # Dataset preparation
├── train.py                 # Training script
├── inference.py             # Inference script
├── requirements.txt         # Dependencies
├── setup.sh                # Linux/Mac setup
├── setup.bat               # Windows setup
└── README.md               # This file
```

## 🚀 Quick Start

### 1. Environment Setup

#### Linux/macOS
```bash
# Clone the repository
git clone <repository-url>
cd fine-tune

# Run setup script
chmod +x setup.sh
./setup.sh

# Activate environment
source venv/bin/activate
```

#### Windows
```cmd
# Clone the repository
git clone <repository-url>
cd fine-tune

# Run setup script
setup.bat

# Activate environment
venv\Scripts\activate.bat
```

#### Manual Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate.bat  # Windows

# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

```bash
# Download and prepare Alpaca dataset
python prepare_data.py --dataset tatsu-lab/alpaca --output-name alpaca_processed

# For other datasets
python prepare_data.py --dataset databricks/databricks-dolly-15k --output-name dolly_processed
python prepare_data.py --dataset sahil2801/CodeAlpaca-20k --output-name code_alpaca_processed
```

### 3. Fine-tune Model

#### Basic Training
```bash
# Fine-tune LLaMA 2-7B with default settings
python train.py --dataset-path data/processed/alpaca_processed
```

#### Advanced Training
```bash
# Custom training with specific parameters
python train.py \
    --model-name meta-llama/Llama-2-7b-hf \
    --dataset-path data/processed/alpaca_processed \
    --num-epochs 3 \
    --batch-size 4 \
    --learning-rate 2e-4 \
    --lora-r 16 \
    --lora-alpha 32 \
    --use-wandb \
    --run-name my-llama-experiment
```

### 4. Run Inference

#### Interactive Chat
```bash
# Chat with your fine-tuned model
python inference.py \
    --model-path meta-llama/Llama-2-7b-hf \
    --adapter-path models/finetuned/llama-lora-16-32/final \
    --interactive
```

#### Single Instruction
```bash
# Single instruction inference
python inference.py \
    --model-path meta-llama/Llama-2-7b-hf \
    --adapter-path models/finetuned/llama-lora-16-32/final \
    --instruction "Explain quantum computing in simple terms"
```

#### Batch Inference
```bash
# Create examples.json with your test cases
python inference.py \
    --model-path meta-llama/Llama-2-7b-hf \
    --adapter-path models/finetuned/llama-lora-16-32/final \
    --batch-file examples/test_examples.json
```

## 🔧 Configuration

### Training Configuration

Edit `config/training_config.yaml` to customize training parameters:

```yaml
# Model Configuration
model:
  name: "meta-llama/Llama-2-7b-hf"
  use_4bit: true
  use_gradient_checkpointing: true

# LoRA Configuration
lora:
  r: 16
  alpha: 32
  dropout: 0.1

# Training Configuration
training:
  num_epochs: 3
  batch_size: 4
  learning_rate: 2e-4
```

### Model Selection

Choose the right model for your hardware:

| Model | Parameters | 4-bit VRAM | Recommended GPU |
|-------|------------|------------|-----------------|
| LLaMA 2-7B | 7B | 4-6GB | RTX 3060, RTX 3080+ |
| LLaMA 2-13B | 13B | 8-10GB | RTX 3090, RTX 4090 |
| LLaMA 2-70B | 70B | 35-40GB | A100 80GB |

## 📊 Hardware Requirements

### Minimum Requirements
- **GPU**: 8GB VRAM (RTX 3060 or better)
- **RAM**: 16GB system RAM
- **Storage**: 50GB free space
- **CUDA**: Version 11.8 or higher

### Recommended Setup
- **GPU**: RTX 4090 (24GB VRAM)
- **RAM**: 32GB system RAM
- **Storage**: 100GB SSD
- **CUDA**: Version 12.1

### Consumer GPU Optimization

For limited VRAM (8-12GB), use these settings:

```bash
python train.py \
    --model-name meta-llama/Llama-2-7b-hf \
    --use-4bit \
    --batch-size 2 \
    --gradient-accumulation-steps 8 \
    --lora-r 8 \
    --max-length 256
```

## 🎯 Use Cases

### 1. Instruction Following
Train models to follow specific instructions better:
```python
{
    "instruction": "Write a professional email",
    "input": "Declining a job offer politely",
    "output": "Dear [Hiring Manager], Thank you for..."
}
```

### 2. Code Generation
Fine-tune for programming tasks:
```python
{
    "instruction": "Write a Python function",
    "input": "Calculate factorial recursively",
    "output": "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n-1)"
}
```

### 3. Domain Adaptation
Adapt models to specific domains (medical, legal, finance):
```python
{
    "instruction": "Explain this medical term",
    "input": "Myocardial infarction",
    "output": "A myocardial infarction, commonly known as a heart attack..."
}
```

## 📈 Monitoring and Logging

### Weights & Biases Integration
```bash
# Enable W&B logging
python train.py --use-wandb --run-name my-experiment

# Login to W&B (first time only)
wandb login
```

### Local Monitoring
- **TensorBoard**: Logs saved to `logs/` directory
- **Console Output**: Real-time training progress
- **Checkpoints**: Saved every 500 steps by default

## 🛠 Advanced Usage

### Custom Datasets

Create your own dataset format:

```python
# custom_dataset.py
def format_custom_prompt(example):
    return {
        "prompt": f"Question: {example['question']}\nAnswer: ",
        "response": example['answer'],
        "text": f"Question: {example['question']}\nAnswer: {example['answer']}"
    }
```

### Multi-GPU Training

For multiple GPUs, use:
```bash
# Automatic multi-GPU
python train.py --dataset-path data/processed/alpaca_processed

# Manual device mapping
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py \
    --dataset-path data/processed/alpaca_processed \
    --batch-size 2
```

### DeepSpeed Integration

For very large models:
```bash
# Install DeepSpeed
pip install deepspeed

# Use DeepSpeed training
python train.py \
    --dataset-path data/processed/alpaca_processed \
    --use-deepspeed \
    --deepspeed-config config/deepspeed.json
```

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size and increase gradient accumulation
   python train.py --batch-size 1 --gradient-accumulation-steps 16
   ```

2. **Model Not Loading**
   ```bash
   # Check Hugging Face access token
   huggingface-cli login
   ```

3. **Slow Training**
   ```bash
   # Enable gradient checkpointing and use smaller model
   python train.py --use-gradient-checkpointing --model-name meta-llama/Llama-2-7b-hf
   ```

### Performance Optimization

1. **Memory Optimization**:
   - Use 4-bit quantization: `--use-4bit`
   - Enable gradient checkpointing: `--use-gradient-checkpointing`
   - Reduce sequence length: `--max-length 256`

2. **Speed Optimization**:
   - Increase batch size if memory allows
   - Use multiple GPUs
   - Enable mixed precision training

## 📚 Additional Resources

### Configuration Files
- `config/training_config.yaml`: Training parameters
- `config/models.yaml`: Model specifications
- `config/datasets.yaml`: Dataset configurations

### Example Scripts
- `examples/basic_training.sh`: Basic training example
- `examples/advanced_training.sh`: Advanced configuration
- `examples/inference_examples.py`: Inference examples

### Notebooks
- `notebooks/data_exploration.ipynb`: Dataset analysis
- `notebooks/model_evaluation.ipynb`: Model evaluation
- `notebooks/parameter_tuning.ipynb`: Hyperparameter tuning

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Meta AI** for the LLaMA models
- **Hugging Face** for the transformers library
- **Microsoft** for the LoRA technique
- **Stanford** for the Alpaca dataset

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/your-repo/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/discussions)
- **Documentation**: [Wiki](https://github.com/your-repo/wiki)

---

**Happy Fine-tuning! 🚀**