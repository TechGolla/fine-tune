@echo off
REM LLaMA Fine-tuning Environment Setup Script for Windows

echo 🚀 Setting up LLaMA Fine-tuning Environment...

REM Check Python version
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Create virtual environment
echo 📦 Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat

REM Upgrade pip
echo ⬆️ Upgrading pip...
python -m pip install --upgrade pip

REM Install PyTorch (CUDA version - adjust based on your setup)
echo 🔥 Installing PyTorch with CUDA support...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

REM Install other requirements
echo 📚 Installing other dependencies...
pip install -r requirements.txt

REM Create necessary directories
echo 📁 Creating directories...
if not exist "data\raw" mkdir data\raw
if not exist "data\processed" mkdir data\processed
if not exist "models\base" mkdir models\base
if not exist "models\finetuned" mkdir models\finetuned
if not exist "logs" mkdir logs

echo ✅ Environment setup complete!
echo 💡 To activate the environment, run: venv\Scripts\activate.bat
echo 🎯 To start fine-tuning, run: python train.py
pause