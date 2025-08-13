#!/bin/bash

# LLaMA Fine-tuning Environment Setup Script
# Compatible with Linux and macOS

set -e

echo "🚀 Setting up LLaMA Fine-tuning Environment..."

# Check Python version
python_version=$(python3 --version 2>&1 | grep -o '[0-9]\+\.[0-9]\+')
echo "Python version: $python_version"

if ! python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)"; then
    echo "❌ Python 3.8 or higher is required"
    exit 1
fi

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo "⬆️ Upgrading pip..."
pip install --upgrade pip

# Install PyTorch (CUDA version - adjust based on your setup)
echo "🔥 Installing PyTorch with CUDA support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other requirements
echo "📚 Installing other dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p data/raw data/processed models/base models/finetuned logs

# Download sample data (optional)
echo "📊 Would you like to download sample dataset? (y/n)"
read -r response
if [[ "$response" =~ ^[Yy]$ ]]; then
    python3 scripts/download_sample_data.py
fi

echo "✅ Environment setup complete!"
echo "💡 To activate the environment, run: source venv/bin/activate"
echo "🎯 To start fine-tuning, run: python train.py"