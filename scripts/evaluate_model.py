#!/usr/bin/env python3
"""
Model Evaluation Script

This script evaluates a fine-tuned model on a set of test prompts
and generates detailed performance metrics.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Any

import torch
from loguru import logger
from transformers import AutoTokenizer
import sys
import os

# Add parent directory to path to import inference module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inference import LlamaInference


class ModelEvaluator:
    """Evaluates model performance on various tasks."""
    
    def __init__(
        self,
        model_path: str,
        adapter_path: str = None,
        use_4bit: bool = True
    ):
        """
        Initialize the evaluator.
        
        Args:
            model_path: Path to base model
            adapter_path: Path to LoRA adapter
            use_4bit: Whether to use 4-bit quantization
        """
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.use_4bit = use_4bit
        
        # Initialize inference engine
        logger.info("Initializing inference engine...")
        self.inference = LlamaInference(
            model_path=model_path,
            adapter_path=adapter_path,
            use_4bit=use_4bit
        )
        
        # Load tokenizer for metrics
        tokenizer_path = adapter_path if adapter_path else model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    def evaluate_single_prompt(
        self,
        prompt_data: Dict[str, Any],
        generation_params: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Evaluate a single prompt.
        
        Args:
            prompt_data: Dictionary with 'instruction', 'input', and metadata
            generation_params: Generation parameters
            
        Returns:
            Evaluation results
        """
        if generation_params is None:
            generation_params = {
                "max_new_tokens": 256,
                "temperature": 0.7,
                "top_p": 0.9
            }
        
        instruction = prompt_data.get("instruction", "")
        input_text = prompt_data.get("input", "")
        
        # Measure inference time
        start_time = time.time()
        response = self.inference.chat(instruction, input_text, **generation_params)
        inference_time = time.time() - start_time
        
        # Calculate metrics
        response_length = len(response)
        response_tokens = len(self.tokenizer.encode(response))
        tokens_per_second = response_tokens / inference_time if inference_time > 0 else 0
        
        # Basic quality checks
        quality_score = self._calculate_quality_score(response, prompt_data)
        
        return {
            "instruction": instruction,
            "input": input_text,
            "response": response,
            "metrics": {
                "inference_time": inference_time,
                "response_length_chars": response_length,
                "response_length_tokens": response_tokens,
                "tokens_per_second": tokens_per_second,
                "quality_score": quality_score
            }
        }
    
    def _calculate_quality_score(
        self,
        response: str,
        prompt_data: Dict[str, Any]
    ) -> float:
        """
        Calculate a basic quality score for the response.
        
        Args:
            response: Generated response
            prompt_data: Original prompt data with expected elements
            
        Returns:
            Quality score between 0 and 1
        """
        score = 0.0
        total_checks = 0
        
        # Check if response is not empty
        if response.strip():
            score += 0.2
        total_checks += 1
        
        # Check response length (not too short, not too long)
        response_length = len(response.split())
        if 10 <= response_length <= 500:
            score += 0.2
        total_checks += 1
        
        # Check for expected topics/keywords if provided
        expected_topics = prompt_data.get("expected_topics", [])
        if expected_topics:
            response_lower = response.lower()
            topic_matches = sum(1 for topic in expected_topics if topic.lower() in response_lower)
            topic_score = topic_matches / len(expected_topics)
            score += topic_score * 0.3
        else:
            score += 0.3  # Give full points if no expected topics
        total_checks += 1
        
        # Check for expected code elements if it's a coding task
        expected_code = prompt_data.get("expected_code", [])
        if expected_code:
            code_matches = sum(1 for code_elem in expected_code if code_elem in response)
            code_score = code_matches / len(expected_code)
            score += code_score * 0.3
        else:
            score += 0.3  # Give full points if no expected code
        total_checks += 1
        
        return min(score / total_checks, 1.0)
    
    def evaluate_batch(
        self,
        test_prompts: List[Dict[str, Any]],
        generation_params: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Evaluate a batch of prompts.
        
        Args:
            test_prompts: List of test prompts
            generation_params: Generation parameters
            
        Returns:
            Batch evaluation results
        """
        logger.info(f"Evaluating {len(test_prompts)} prompts...")
        
        results = []
        total_inference_time = 0
        total_tokens = 0
        quality_scores = []
        
        for i, prompt_data in enumerate(test_prompts):
            logger.info(f"Evaluating prompt {i+1}/{len(test_prompts)}")
            
            try:
                result = self.evaluate_single_prompt(prompt_data, generation_params)
                results.append(result)
                
                # Accumulate metrics
                metrics = result["metrics"]
                total_inference_time += metrics["inference_time"]
                total_tokens += metrics["response_length_tokens"]
                quality_scores.append(metrics["quality_score"])
                
            except Exception as e:
                logger.error(f"Error evaluating prompt {i+1}: {e}")
                results.append({
                    "instruction": prompt_data.get("instruction", ""),
                    "input": prompt_data.get("input", ""),
                    "response": f"ERROR: {str(e)}",
                    "metrics": {
                        "inference_time": 0,
                        "response_length_chars": 0,
                        "response_length_tokens": 0,
                        "tokens_per_second": 0,
                        "quality_score": 0
                    }
                })
        
        # Calculate aggregate metrics
        avg_inference_time = total_inference_time / len(test_prompts)
        avg_tokens_per_second = total_tokens / total_inference_time if total_inference_time > 0 else 0
        avg_quality_score = sum(quality_scores) / len(quality_scores) if quality_scores else 0
        
        aggregate_metrics = {
            "total_prompts": len(test_prompts),
            "avg_inference_time": avg_inference_time,
            "total_inference_time": total_inference_time,
            "avg_tokens_per_second": avg_tokens_per_second,
            "avg_quality_score": avg_quality_score,
            "quality_score_std": self._calculate_std(quality_scores),
            "model_info": {
                "model_path": self.model_path,
                "adapter_path": self.adapter_path,
                "use_4bit": self.use_4bit
            }
        }
        
        return {
            "aggregate_metrics": aggregate_metrics,
            "detailed_results": results
        }
    
    def _calculate_std(self, values: List[float]) -> float:
        """Calculate standard deviation."""
        if not values:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5
    
    def generate_report(self, evaluation_results: Dict[str, Any]) -> str:
        """
        Generate a human-readable evaluation report.
        
        Args:
            evaluation_results: Results from evaluate_batch
            
        Returns:
            Formatted report string
        """
        metrics = evaluation_results["aggregate_metrics"]
        results = evaluation_results["detailed_results"]
        
        report = []
        report.append("=" * 60)
        report.append("🔍 MODEL EVALUATION REPORT")
        report.append("=" * 60)
        
        # Model info
        report.append(f"\n📋 Model Information:")
        report.append(f"  Model Path: {metrics['model_info']['model_path']}")
        report.append(f"  Adapter Path: {metrics['model_info']['adapter_path']}")
        report.append(f"  4-bit Quantization: {metrics['model_info']['use_4bit']}")
        
        # Performance metrics
        report.append(f"\n⚡ Performance Metrics:")
        report.append(f"  Total Prompts: {metrics['total_prompts']}")
        report.append(f"  Average Inference Time: {metrics['avg_inference_time']:.2f}s")
        report.append(f"  Average Tokens/Second: {metrics['avg_tokens_per_second']:.1f}")
        report.append(f"  Total Evaluation Time: {metrics['total_inference_time']:.2f}s")
        
        # Quality metrics
        report.append(f"\n🎯 Quality Metrics:")
        report.append(f"  Average Quality Score: {metrics['avg_quality_score']:.3f}")
        report.append(f"  Quality Score Std Dev: {metrics['quality_score_std']:.3f}")
        
        # Top performing prompts
        sorted_results = sorted(results, key=lambda x: x["metrics"]["quality_score"], reverse=True)
        report.append(f"\n🏆 Top 3 Performing Prompts:")
        for i, result in enumerate(sorted_results[:3]):
            score = result["metrics"]["quality_score"]
            instruction = result["instruction"][:50] + "..." if len(result["instruction"]) > 50 else result["instruction"]
            report.append(f"  {i+1}. Score: {score:.3f} - {instruction}")
        
        # Bottom performing prompts
        report.append(f"\n⚠️  Bottom 3 Performing Prompts:")
        for i, result in enumerate(sorted_results[-3:]):
            score = result["metrics"]["quality_score"]
            instruction = result["instruction"][:50] + "..." if len(result["instruction"]) > 50 else result["instruction"]
            report.append(f"  {i+1}. Score: {score:.3f} - {instruction}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)


def main():
    """Main function for model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned LLaMA model")
    
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to base model")
    parser.add_argument("--adapter-path", type=str, default=None,
                        help="Path to LoRA adapter")
    parser.add_argument("--test-file", type=str, required=True,
                        help="JSON file with test prompts")
    parser.add_argument("--output-file", type=str, default="evaluation_results.json",
                        help="Output file for results")
    parser.add_argument("--use-4bit", action="store_true", default=True,
                        help="Use 4-bit quantization")
    parser.add_argument("--no-4bit", dest="use_4bit", action="store_false",
                        help="Disable 4-bit quantization")
    
    # Generation parameters
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Generation temperature")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Top-p sampling")
    
    args = parser.parse_args()
    
    # Load test prompts
    logger.info(f"Loading test prompts from {args.test_file}")
    with open(args.test_file, 'r') as f:
        test_prompts = json.load(f)
    
    logger.info(f"Loaded {len(test_prompts)} test prompts")
    
    # Initialize evaluator
    evaluator = ModelEvaluator(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        use_4bit=args.use_4bit
    )
    
    # Run evaluation
    generation_params = {
        "max_new_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p
    }
    
    results = evaluator.evaluate_batch(test_prompts, generation_params)
    
    # Save results
    logger.info(f"Saving results to {args.output_file}")
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Generate and print report
    report = evaluator.generate_report(results)
    print(report)
    
    # Save report
    report_file = args.output_file.replace('.json', '_report.txt')
    with open(report_file, 'w') as f:
        f.write(report)
    
    logger.info(f"Report saved to {report_file}")
    logger.info("✅ Evaluation completed successfully!")


if __name__ == "__main__":
    main()