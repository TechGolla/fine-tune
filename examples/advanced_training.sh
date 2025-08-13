#!/bin/bash

# Advanced LLaMA Fine-tuning Example
# This script demonstrates advanced configuration with monitoring and optimization

echo "🚀 Advanced LLaMA Fine-tuning Example"
echo "===================================="

# Configuration
MODEL_NAME="meta-llama/Llama-2-7b-hf"
DATASET="tatsu-lab/alpaca"
OUTPUT_NAME="alpaca_advanced"
RUN_NAME="llama2-7b-alpaca-$(date +%Y%m%d-%H%M%S)"

# Advanced settings
NUM_EPOCHS=3
BATCH_SIZE=4
GRAD_ACCUM_STEPS=4
LEARNING_RATE=2e-4
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.1
MAX_LENGTH=512

echo "🔧 Configuration:"
echo "  Model: $MODEL_NAME"
echo "  Dataset: $DATASET"
echo "  Epochs: $NUM_EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LEARNING_RATE"
echo "  LoRA r: $LORA_R"
echo "  LoRA alpha: $LORA_ALPHA"
echo "  Max Length: $MAX_LENGTH"
echo "  Run Name: $RUN_NAME"

# Step 1: Prepare dataset with custom settings
echo "📊 Step 1: Preparing dataset with advanced settings..."
python prepare_data.py \
    --dataset "$DATASET" \
    --model-name "$MODEL_NAME" \
    --max-length $MAX_LENGTH \
    --train-size 0.95 \
    --output-name "$OUTPUT_NAME"

if [ $? -ne 0 ]; then
    echo "❌ Dataset preparation failed"
    exit 1
fi

# Step 2: Advanced training with monitoring
echo "🚀 Step 2: Starting advanced training with monitoring..."
python train.py \
    --model-name "$MODEL_NAME" \
    --dataset-path "data/processed/$OUTPUT_NAME" \
    --num-epochs $NUM_EPOCHS \
    --batch-size $BATCH_SIZE \
    --gradient-accumulation-steps $GRAD_ACCUM_STEPS \
    --learning-rate $LEARNING_RATE \
    --warmup-ratio 0.1 \
    --lora-r $LORA_R \
    --lora-alpha $LORA_ALPHA \
    --lora-dropout $LORA_DROPOUT \
    --use-4bit \
    --use-gradient-checkpointing \
    --logging-steps 5 \
    --save-steps 200 \
    --eval-steps 200 \
    --use-wandb \
    --run-name "$RUN_NAME"

if [ $? -ne 0 ]; then
    echo "❌ Training failed"
    exit 1
fi

# Step 3: Comprehensive inference testing
echo "🧪 Step 3: Running comprehensive inference tests..."

# Test different types of instructions
ADAPTER_PATH="models/finetuned/llama-lora-$LORA_R-$LORA_ALPHA/final"

echo "Testing instruction following..."
python inference.py \
    --model-path "$MODEL_NAME" \
    --adapter-path "$ADAPTER_PATH" \
    --instruction "Write a Python function to calculate the Fibonacci sequence" \
    --max-tokens 256 \
    --temperature 0.7

echo "Testing reasoning..."
python inference.py \
    --model-path "$MODEL_NAME" \
    --adapter-path "$ADAPTER_PATH" \
    --instruction "Explain the pros and cons of renewable energy" \
    --max-tokens 300 \
    --temperature 0.8

echo "Testing creative writing..."
python inference.py \
    --model-path "$MODEL_NAME" \
    --adapter-path "$ADAPTER_PATH" \
    --instruction "Write a short story about a robot learning to paint" \
    --max-tokens 400 \
    --temperature 0.9

# Step 4: Generate evaluation report
echo "📈 Step 4: Generating evaluation report..."
python scripts/evaluate_model.py \
    --model-path "$MODEL_NAME" \
    --adapter-path "$ADAPTER_PATH" \
    --test-file "examples/evaluation_prompts.json" \
    --output-file "logs/evaluation_$RUN_NAME.json"

echo "✅ Advanced fine-tuning completed successfully!"
echo "📊 Check logs/evaluation_$RUN_NAME.json for detailed results"
echo "🎯 Model saved to: $ADAPTER_PATH"
echo "💡 Start interactive chat: python inference.py --model-path $MODEL_NAME --adapter-path $ADAPTER_PATH --interactive"