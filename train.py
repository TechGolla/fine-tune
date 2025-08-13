#!/usr/bin/env python3
"""
LLaMA Fine-tuning Script with LoRA (Low-Rank Adaptation)

This script implements efficient fine-tuning of LLaMA models using LoRA
with support for 4-bit quantization for consumer GPUs.
"""

import argparse
import json
import os
import warnings
from pathlib import Path
from typing import Optional

import torch
from datasets import load_from_disk
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)
from loguru import logger
import wandb

# Suppress warnings
warnings.filterwarnings("ignore")


class LlamaTrainer:
    """Handles LLaMA model fine-tuning with LoRA."""
    
    def __init__(
        self,
        model_name: str = "meta-llama/Llama-2-7b-hf",
        use_4bit: bool = True,
        use_gradient_checkpointing: bool = True
    ):
        """
        Initialize the trainer.
        
        Args:
            model_name: Base model name from Hugging Face
            use_4bit: Whether to use 4-bit quantization
            use_gradient_checkpointing: Whether to use gradient checkpointing
        """
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.use_gradient_checkpointing = use_gradient_checkpointing
        
        self.model = None
        self.tokenizer = None
        self.peft_model = None
        
        # Create output directories
        self.output_dir = Path("models/finetuned")
        self.logs_dir = Path("logs")
        
        for dir_path in [self.output_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def setup_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """
        Setup 4-bit quantization configuration for memory efficiency.
        
        Returns:
            BitsAndBytesConfig if 4-bit quantization is enabled
        """
        if not self.use_4bit:
            return None
            
        logger.info("Configuring 4-bit quantization for memory efficiency")
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        
        return quantization_config
    
    def load_model_and_tokenizer(self) -> None:
        """Load the base model and tokenizer."""
        logger.info(f"Loading model and tokenizer: {self.model_name}")
        
        # Setup quantization
        quantization_config = self.setup_quantization_config()
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right"
        )
        
        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.float16,
            "device_map": "auto",
        }
        
        if quantization_config:
            model_kwargs["quantization_config"] = quantization_config
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs
        )
        
        # Enable gradient checkpointing for memory efficiency
        if self.use_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        
        logger.info(f"Model loaded. Parameters: {self.model.num_parameters():,}")
    
    def setup_lora_config(
        self,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.1,
        target_modules: Optional[list] = None
    ) -> LoraConfig:
        """
        Setup LoRA configuration.
        
        Args:
            r: LoRA rank
            alpha: LoRA alpha parameter
            dropout: LoRA dropout
            target_modules: Target modules for LoRA adaptation
            
        Returns:
            LoRA configuration
        """
        if target_modules is None:
            # Default target modules for LLaMA
            target_modules = [
                "q_proj",
                "k_proj", 
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
                "lm_head",
            ]
        
        logger.info(f"Setting up LoRA config: r={r}, alpha={alpha}, dropout={dropout}")
        logger.info(f"Target modules: {target_modules}")
        
        lora_config = LoraConfig(
            r=r,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        return lora_config
    
    def prepare_model_for_training(self, lora_config: LoraConfig) -> None:
        """
        Prepare the model for LoRA fine-tuning.
        
        Args:
            lora_config: LoRA configuration
        """
        logger.info("Preparing model for LoRA training")
        
        # Prepare model for k-bit training if using quantization
        if self.use_4bit:
            self.model = prepare_model_for_kbit_training(self.model)
        
        # Apply LoRA
        self.peft_model = get_peft_model(self.model, lora_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.peft_model.parameters())
        
        logger.info(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params:.2%})")
        logger.info(f"Total parameters: {total_params:,}")
    
    def load_dataset(self, dataset_path: str):
        """
        Load processed dataset from disk.
        
        Args:
            dataset_path: Path to processed dataset
            
        Returns:
            Loaded dataset
        """
        logger.info(f"Loading dataset from {dataset_path}")
        
        dataset = load_from_disk(dataset_path)
        
        logger.info(f"Dataset loaded - Train: {len(dataset['train'])}, Test: {len(dataset['test'])}")
        
        return dataset
    
    def train(
        self,
        dataset_path: str,
        output_dir: Optional[str] = None,
        num_epochs: int = 3,
        batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        learning_rate: float = 2e-4,
        warmup_ratio: float = 0.1,
        logging_steps: int = 10,
        save_steps: int = 500,
        eval_steps: int = 500,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        use_wandb: bool = False,
        run_name: Optional[str] = None
    ) -> None:
        """
        Run the fine-tuning process.
        
        Args:
            dataset_path: Path to processed dataset
            output_dir: Output directory for checkpoints
            num_epochs: Number of training epochs
            batch_size: Training batch size
            gradient_accumulation_steps: Gradient accumulation steps
            learning_rate: Learning rate
            warmup_ratio: Warmup ratio
            logging_steps: Logging frequency
            save_steps: Checkpoint saving frequency
            eval_steps: Evaluation frequency
            lora_r: LoRA rank
            lora_alpha: LoRA alpha
            lora_dropout: LoRA dropout
            use_wandb: Whether to use Weights & Biases logging
            run_name: Name for the training run
        """
        # Initialize wandb if requested
        if use_wandb:
            wandb.init(
                project="llama-finetuning",
                name=run_name or f"llama-lora-{lora_r}-{lora_alpha}",
                config={
                    "model_name": self.model_name,
                    "lora_r": lora_r,
                    "lora_alpha": lora_alpha,
                    "lora_dropout": lora_dropout,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "num_epochs": num_epochs,
                }
            )
        
        # Load model and tokenizer
        self.load_model_and_tokenizer()
        
        # Setup LoRA
        lora_config = self.setup_lora_config(
            r=lora_r,
            alpha=lora_alpha,
            dropout=lora_dropout
        )
        
        # Prepare model for training
        self.prepare_model_for_training(lora_config)
        
        # Load dataset
        dataset = self.load_dataset(dataset_path)
        
        # Setup data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        # Setup output directory
        if output_dir is None:
            output_dir = self.output_dir / f"llama-lora-{lora_r}-{lora_alpha}"
        
        # Setup training arguments
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            optim="paged_adamw_32bit",
            save_steps=save_steps,
            logging_steps=logging_steps,
            learning_rate=learning_rate,
            weight_decay=0.001,
            fp16=True,
            bf16=False,
            max_grad_norm=0.3,
            max_steps=-1,
            warmup_ratio=warmup_ratio,
            group_by_length=True,
            lr_scheduler_type="linear",
            report_to="wandb" if use_wandb else None,
            evaluation_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            dataloader_pin_memory=False,
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.peft_model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
            tokenizer=self.tokenizer,
            data_collator=data_collator,
        )
        
        # Start training
        logger.info("🚀 Starting training...")
        trainer.train()
        
        # Save the final model
        final_output_dir = output_dir / "final"
        trainer.save_model(str(final_output_dir))
        
        # Save LoRA adapter
        self.peft_model.save_pretrained(str(final_output_dir))
        
        logger.info(f"✅ Training completed! Model saved to {final_output_dir}")
        
        # Log training summary
        if use_wandb:
            wandb.finish()


def main():
    """Main function to run training."""
    parser = argparse.ArgumentParser(description="Fine-tune LLaMA with LoRA")
    
    # Model arguments
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-2-7b-hf",
                        help="Base model name")
    parser.add_argument("--dataset-path", type=str, default="data/processed/alpaca_processed",
                        help="Path to processed dataset")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for checkpoints")
    
    # Training arguments
    parser.add_argument("--num-epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Training batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--warmup-ratio", type=float, default=0.1,
                        help="Warmup ratio")
    
    # LoRA arguments
    parser.add_argument("--lora-r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32,
                        help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.1,
                        help="LoRA dropout")
    
    # Optimization arguments
    parser.add_argument("--use-4bit", action="store_true", default=True,
                        help="Use 4-bit quantization")
    parser.add_argument("--no-4bit", dest="use_4bit", action="store_false",
                        help="Disable 4-bit quantization")
    parser.add_argument("--use-gradient-checkpointing", action="store_true", default=True,
                        help="Use gradient checkpointing")
    
    # Logging arguments
    parser.add_argument("--use-wandb", action="store_true",
                        help="Use Weights & Biases logging")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Name for the training run")
    parser.add_argument("--logging-steps", type=int, default=10,
                        help="Logging frequency")
    parser.add_argument("--save-steps", type=int, default=500,
                        help="Checkpoint saving frequency")
    parser.add_argument("--eval-steps", type=int, default=500,
                        help="Evaluation frequency")
    
    # Other arguments
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Initialize trainer
    trainer = LlamaTrainer(
        model_name=args.model_name,
        use_4bit=args.use_4bit,
        use_gradient_checkpointing=args.use_gradient_checkpointing
    )
    
    # Start training
    try:
        trainer.train(
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            use_wandb=args.use_wandb,
            run_name=args.run_name
        )
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise


if __name__ == "__main__":
    main()