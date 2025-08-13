#!/bin/bash

# Basic LLaMA Fine-tuning Example
# This script demonstrates the simplest way to fine-tune a LLaMA model

echo "🦙 Basic LLaMA Fine-tuning Example"
echo "================================="

# Set variables
MODEL_NAME="meta-llama/Llama-2-7b-hf"
DATASET="tatsu-lab/alpaca"
OUTPUT_NAME="alpaca_basic"

echo "📊 Step 1: Preparing dataset..."
python prepare_data.py \
    --dataset "$DATASET" \
    --model-name "$MODEL_NAME" \
    --max-length 512 \
    --output-name "$OUTPUT_NAME"

if [ $? -ne 0 ]; then
    echo "❌ Dataset preparation failed"
    exit 1
fi

echo "🚀 Step 2: Starting training..."
python train.py \
    --model-name "$MODEL_NAME" \
    --dataset-path "data/processed/$OUTPUT_NAME" \
    --num-epochs 1 \
    --batch-size 4 \
    --gradient-accumulation-steps 4 \
    --learning-rate 2e-4 \
    --lora-r 16 \
    --lora-alpha 32 \
    --logging-steps 10 \
    --save-steps 100 \
    --eval-steps 100

if [ $? -ne 0 ]; then
    echo "❌ Training failed"
    exit 1
fi

echo "🎯 Step 3: Testing inference..."
python inference.py \
    --model-path "$MODEL_NAME" \
    --adapter-path "models/finetuned/llama-lora-16-32/final" \
    --instruction "Explain what machine learning is in simple terms"

echo "✅ Basic fine-tuning completed successfully!"
echo "💡 Try interactive chat: python inference.py --model-path $MODEL_NAME --adapter-path models/finetuned/llama-lora-16-32/final --interactive"