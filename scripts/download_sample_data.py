#!/usr/bin/env python3
"""
Sample Data Download Script

Downloads and prepares sample datasets for quick experimentation.
"""

import argparse
from pathlib import Path
from datasets import load_dataset
from loguru import logger
import json


def download_alpaca_sample(output_dir: Path, sample_size: int = 1000):
    """Download a sample of the Alpaca dataset."""
    logger.info(f"Downloading Alpaca sample ({sample_size} examples)...")
    
    dataset = load_dataset("tatsu-lab/alpaca")
    train_data = dataset["train"]
    
    # Take a sample
    sample_data = train_data.select(range(min(sample_size, len(train_data))))
    
    # Convert to list of dictionaries
    sample_list = []
    for example in sample_data:
        sample_list.append({
            "instruction": example["instruction"],
            "input": example["input"],
            "output": example["output"]
        })
    
    # Save to JSON
    output_file = output_dir / "alpaca_sample.json"
    with open(output_file, 'w') as f:
        json.dump(sample_list, f, indent=2)
    
    logger.info(f"Saved {len(sample_list)} examples to {output_file}")


def download_dolly_sample(output_dir: Path, sample_size: int = 500):
    """Download a sample of the Dolly dataset."""
    logger.info(f"Downloading Dolly sample ({sample_size} examples)...")
    
    dataset = load_dataset("databricks/databricks-dolly-15k")
    train_data = dataset["train"]
    
    # Take a sample
    sample_data = train_data.select(range(min(sample_size, len(train_data))))
    
    # Convert to list of dictionaries
    sample_list = []
    for example in sample_data:
        sample_list.append({
            "instruction": example["instruction"],
            "context": example.get("context", ""),
            "response": example["response"],
            "category": example.get("category", "")
        })
    
    # Save to JSON
    output_file = output_dir / "dolly_sample.json"
    with open(output_file, 'w') as f:
        json.dump(sample_list, f, indent=2)
    
    logger.info(f"Saved {len(sample_list)} examples to {output_file}")


def create_custom_sample(output_dir: Path):
    """Create a small custom dataset for testing."""
    logger.info("Creating custom sample dataset...")
    
    custom_data = [
        {
            "instruction": "Explain a concept in simple terms",
            "input": "Machine learning",
            "output": "Machine learning is a type of artificial intelligence where computers learn to make predictions or decisions by finding patterns in data, without being explicitly programmed for each specific task."
        },
        {
            "instruction": "Write a Python function",
            "input": "Calculate the factorial of a number",
            "output": "def factorial(n):\n    if n <= 1:\n        return 1\n    else:\n        return n * factorial(n - 1)\n\n# Example usage:\n# print(factorial(5))  # Output: 120"
        },
        {
            "instruction": "Provide practical advice",
            "input": "How to improve focus while working",
            "output": "Here are some tips to improve focus: 1) Remove distractions like phones and social media, 2) Break work into smaller, manageable tasks, 3) Use the Pomodoro Technique (25 minutes focused work, 5 minute break), 4) Create a dedicated workspace, 5) Take regular breaks to avoid mental fatigue."
        },
        {
            "instruction": "Summarize information",
            "input": "The benefits of renewable energy include reduced greenhouse gas emissions, energy independence, job creation in green sectors, and long-term cost savings despite higher initial investments.",
            "output": "Renewable energy offers four main benefits: it reduces harmful emissions, increases energy independence, creates green jobs, and provides long-term financial savings despite higher upfront costs."
        },
        {
            "instruction": "Create a step-by-step guide",
            "input": "How to make a paper airplane",
            "output": "1. Take a standard 8.5x11 inch paper\n2. Fold it in half lengthwise, then unfold\n3. Fold the top corners down to the center crease\n4. Fold the angled edges to the center again\n5. Fold the plane in half along the original crease\n6. Create wings by folding each side down to align with the bottom\n7. Throw with a gentle, level motion"
        }
    ]
    
    # Save to JSON
    output_file = output_dir / "custom_sample.json"
    with open(output_file, 'w') as f:
        json.dump(custom_data, f, indent=2)
    
    logger.info(f"Saved {len(custom_data)} custom examples to {output_file}")


def main():
    """Main function to download sample datasets."""
    parser = argparse.ArgumentParser(description="Download sample datasets")
    
    parser.add_argument("--output-dir", type=str, default="data/raw",
                        help="Output directory for sample data")
    parser.add_argument("--alpaca-size", type=int, default=1000,
                        help="Size of Alpaca sample")
    parser.add_argument("--dolly-size", type=int, default=500,
                        help="Size of Dolly sample")
    parser.add_argument("--skip-alpaca", action="store_true",
                        help="Skip downloading Alpaca sample")
    parser.add_argument("--skip-dolly", action="store_true",
                        help="Skip downloading Dolly sample")
    parser.add_argument("--skip-custom", action="store_true",
                        help="Skip creating custom sample")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Downloading sample datasets to {output_dir}")
    
    try:
        # Download samples
        if not args.skip_alpaca:
            download_alpaca_sample(output_dir, args.alpaca_size)
        
        if not args.skip_dolly:
            download_dolly_sample(output_dir, args.dolly_size)
        
        if not args.skip_custom:
            create_custom_sample(output_dir)
        
        logger.info("✅ Sample data download completed!")
        logger.info(f"📁 Data saved to: {output_dir}")
        logger.info("💡 Use these samples with prepare_data.py to create training datasets")
        
    except Exception as e:
        logger.error(f"❌ Error downloading sample data: {e}")
        raise


if __name__ == "__main__":
    main()