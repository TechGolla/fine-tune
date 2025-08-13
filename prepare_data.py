#!/usr/bin/env python3
"""
Data Preparation Script for LLaMA Fine-tuning

This script downloads, processes, and prepares datasets for fine-tuning.
Supports various instruction-following datasets from Hugging Face.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer
from loguru import logger


class DataProcessor:
    """Handles dataset loading, processing, and tokenization for fine-tuning."""
    
    def __init__(self, model_name: str = "meta-llama/Llama-2-7b-hf", max_length: int = 512):
        """
        Initialize the data processor.
        
        Args:
            model_name: Name of the base model for tokenizer
            max_length: Maximum sequence length for tokenization
        """
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = None
        
        # Create data directories
        self.data_dir = Path("data")
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        for dir_path in [self.raw_dir, self.processed_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def load_tokenizer(self) -> None:
        """Load and configure the tokenizer."""
        logger.info(f"Loading tokenizer for {self.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right"
        )
        
        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        logger.info(f"Tokenizer loaded. Vocab size: {len(self.tokenizer)}")
    
    def load_dataset(self, dataset_name: str, subset: Optional[str] = None) -> DatasetDict:
        """
        Load dataset from Hugging Face Hub.
        
        Args:
            dataset_name: Name of the dataset (e.g., "tatsu-lab/alpaca")
            subset: Optional subset name
            
        Returns:
            Loaded dataset
        """
        logger.info(f"Loading dataset: {dataset_name}")
        
        try:
            if subset:
                dataset = load_dataset(dataset_name, subset)
            else:
                dataset = load_dataset(dataset_name)
            
            logger.info(f"Dataset loaded successfully. Splits: {list(dataset.keys())}")
            return dataset
            
        except Exception as e:
            logger.error(f"Failed to load dataset {dataset_name}: {e}")
            raise
    
    def format_alpaca_prompt(self, example: Dict) -> Dict:
        """
        Format Alpaca-style prompts for instruction following.
        
        Args:
            example: Single example from dataset
            
        Returns:
            Formatted example with prompt and response
        """
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output = example.get("output", "")
        
        # Create the prompt template
        if input_text:
            prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""
        else:
            prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""
        
        return {
            "prompt": prompt,
            "response": output,
            "text": prompt + output
        }
    
    def tokenize_function(self, examples: Dict) -> Dict:
        """
        Tokenize the examples for training.
        
        Args:
            examples: Batch of examples
            
        Returns:
            Tokenized examples
        """
        # Tokenize the full text (prompt + response)
        model_inputs = self.tokenizer(
            examples["text"],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None
        )
        
        # For causal LM, labels are the same as input_ids
        model_inputs["labels"] = model_inputs["input_ids"].copy()
        
        return model_inputs
    
    def process_dataset(
        self, 
        dataset_name: str, 
        subset: Optional[str] = None,
        train_size: float = 0.9,
        format_function=None
    ) -> DatasetDict:
        """
        Process and prepare dataset for fine-tuning.
        
        Args:
            dataset_name: Name of the dataset
            subset: Optional subset name
            train_size: Proportion of data for training
            format_function: Custom formatting function
            
        Returns:
            Processed and tokenized dataset
        """
        # Load raw dataset
        raw_dataset = self.load_dataset(dataset_name, subset)
        
        # Use the main split or combine all splits
        if "train" in raw_dataset:
            dataset = raw_dataset["train"]
        else:
            # If no train split, use the first available split
            split_name = list(raw_dataset.keys())[0]
            dataset = raw_dataset[split_name]
            logger.warning(f"No 'train' split found, using '{split_name}'")
        
        # Apply formatting function
        if format_function is None:
            format_function = self.format_alpaca_prompt
            
        logger.info("Formatting prompts...")
        formatted_dataset = dataset.map(
            format_function,
            desc="Formatting prompts"
        )
        
        # Split into train/validation
        logger.info(f"Splitting dataset (train: {train_size:.1%})")
        split_dataset = formatted_dataset.train_test_split(
            test_size=1 - train_size,
            seed=42
        )
        
        # Load tokenizer if not already loaded
        if self.tokenizer is None:
            self.load_tokenizer()
        
        # Tokenize the dataset
        logger.info("Tokenizing dataset...")
        tokenized_dataset = split_dataset.map(
            self.tokenize_function,
            batched=True,
            desc="Tokenizing",
            remove_columns=split_dataset["train"].column_names
        )
        
        return tokenized_dataset
    
    def save_dataset(self, dataset: DatasetDict, name: str) -> None:
        """
        Save processed dataset to disk.
        
        Args:
            dataset: Processed dataset
            name: Name for the saved dataset
        """
        save_path = self.processed_dir / name
        logger.info(f"Saving dataset to {save_path}")
        
        dataset.save_to_disk(str(save_path))
        
        # Save metadata
        metadata = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "train_samples": len(dataset["train"]),
            "test_samples": len(dataset["test"]),
            "vocab_size": len(self.tokenizer)
        }
        
        with open(save_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Dataset saved successfully. Train: {len(dataset['train'])}, Test: {len(dataset['test'])}")


def main():
    """Main function to run data preparation."""
    parser = argparse.ArgumentParser(description="Prepare data for LLaMA fine-tuning")
    parser.add_argument(
        "--dataset", 
        type=str, 
        default="tatsu-lab/alpaca",
        help="Dataset name from Hugging Face Hub"
    )
    parser.add_argument(
        "--subset", 
        type=str, 
        default=None,
        help="Dataset subset (if applicable)"
    )
    parser.add_argument(
        "--model-name", 
        type=str, 
        default="meta-llama/Llama-2-7b-hf",
        help="Base model name for tokenizer"
    )
    parser.add_argument(
        "--max-length", 
        type=int, 
        default=512,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--train-size", 
        type=float, 
        default=0.9,
        help="Proportion of data for training"
    )
    parser.add_argument(
        "--output-name", 
        type=str, 
        default="alpaca_processed",
        help="Name for the output dataset"
    )
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = DataProcessor(
        model_name=args.model_name,
        max_length=args.max_length
    )
    
    # Process dataset
    try:
        processed_dataset = processor.process_dataset(
            dataset_name=args.dataset,
            subset=args.subset,
            train_size=args.train_size
        )
        
        # Save processed dataset
        processor.save_dataset(processed_dataset, args.output_name)
        
        logger.info("✅ Data preparation completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Data preparation failed: {e}")
        raise


if __name__ == "__main__":
    main()