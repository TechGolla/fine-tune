#!/usr/bin/env python3
"""
LLaMA Inference Script

This script loads a fine-tuned LLaMA model and provides interactive inference
capabilities with support for both base models and LoRA-adapted models.
"""

import argparse
import json
import warnings
from pathlib import Path
from typing import List, Optional, Dict, Any

import torch
from peft import PeftModel, PeftConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    BitsAndBytesConfig
)
from loguru import logger

# Suppress warnings
warnings.filterwarnings("ignore")


class LlamaInference:
    """Handles LLaMA model inference with support for LoRA adapters."""
    
    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        use_4bit: bool = True,
        device: str = "auto"
    ):
        """
        Initialize the inference engine.
        
        Args:
            model_path: Path to base model or model name
            adapter_path: Path to LoRA adapter (if applicable)
            use_4bit: Whether to use 4-bit quantization
            device: Device to load model on
        """
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.use_4bit = use_4bit
        self.device = device
        
        self.model = None
        self.tokenizer = None
        self.generation_config = None
        
        # Load model and tokenizer
        self.load_model_and_tokenizer()
        self.setup_generation_config()
    
    def setup_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """Setup 4-bit quantization configuration."""
        if not self.use_4bit:
            return None
            
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    
    def load_model_and_tokenizer(self) -> None:
        """Load the model and tokenizer."""
        logger.info(f"Loading model from: {self.model_path}")
        
        # Setup quantization
        quantization_config = self.setup_quantization_config()
        
        # Load tokenizer
        tokenizer_path = self.adapter_path if self.adapter_path else self.model_path
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            padding_side="left"  # For inference
        )
        
        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load base model
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.float16,
            "device_map": self.device,
        }
        
        if quantization_config:
            model_kwargs["quantization_config"] = quantization_config
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            **model_kwargs
        )
        
        # Load LoRA adapter if specified
        if self.adapter_path:
            logger.info(f"Loading LoRA adapter from: {self.adapter_path}")
            self.model = PeftModel.from_pretrained(
                self.model,
                self.adapter_path,
                torch_dtype=torch.float16,
            )
            self.model = self.model.merge_and_unload()  # Merge adapter for inference
        
        # Set to evaluation mode
        self.model.eval()
        
        logger.info(f"Model loaded successfully. Parameters: {self.model.num_parameters():,}")
    
    def setup_generation_config(
        self,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        do_sample: bool = True
    ) -> None:
        """
        Setup generation configuration.
        
        Args:
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            top_k: Top-k sampling parameter
            repetition_penalty: Repetition penalty
            do_sample: Whether to use sampling
        """
        self.generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
    
    def format_prompt(self, instruction: str, input_text: str = "") -> str:
        """
        Format prompt in Alpaca style.
        
        Args:
            instruction: The instruction
            input_text: Optional input context
            
        Returns:
            Formatted prompt
        """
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
        return prompt
    
    def generate_response(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs
    ) -> str:
        """
        Generate response for a given prompt.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Override max new tokens
            temperature: Override temperature
            top_p: Override top_p
            **kwargs: Additional generation arguments
            
        Returns:
            Generated response
        """
        # Update generation config if parameters provided
        generation_config = self.generation_config
        if any([max_new_tokens, temperature, top_p, kwargs]):
            config_dict = generation_config.to_dict()
            if max_new_tokens:
                config_dict["max_new_tokens"] = max_new_tokens
            if temperature:
                config_dict["temperature"] = temperature
            if top_p:
                config_dict["top_p"] = top_p
            config_dict.update(kwargs)
            generation_config = GenerationConfig(**config_dict)
        
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.model.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
                use_cache=True
            )
        
        # Decode response
        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        
        return response.strip()
    
    def chat(self, instruction: str, input_text: str = "", **kwargs) -> str:
        """
        Chat interface for single instruction.
        
        Args:
            instruction: The instruction
            input_text: Optional input context
            **kwargs: Generation parameters
            
        Returns:
            Model response
        """
        prompt = self.format_prompt(instruction, input_text)
        return self.generate_response(prompt, **kwargs)
    
    def interactive_chat(self) -> None:
        """Start interactive chat session."""
        logger.info("🚀 Starting interactive chat session. Type 'quit' to exit.")
        logger.info("📝 You can provide both instruction and input, or just instruction.")
        
        while True:
            try:
                print("\n" + "="*50)
                instruction = input("💬 Instruction: ").strip()
                
                if instruction.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if not instruction:
                    print("❌ Please provide an instruction.")
                    continue
                
                input_text = input("📝 Input (optional): ").strip()
                
                # Optional generation parameters
                print("\n🎛️ Generation parameters (press Enter for defaults):")
                max_tokens_input = input("   Max tokens (512): ").strip()
                temperature_input = input("   Temperature (0.7): ").strip()
                top_p_input = input("   Top-p (0.9): ").strip()
                
                # Parse parameters
                gen_kwargs = {}
                if max_tokens_input:
                    gen_kwargs["max_new_tokens"] = int(max_tokens_input)
                if temperature_input:
                    gen_kwargs["temperature"] = float(temperature_input)
                if top_p_input:
                    gen_kwargs["top_p"] = float(top_p_input)
                
                print("\n🤖 Generating response...")
                response = self.chat(instruction, input_text, **gen_kwargs)
                
                print(f"\n🎯 Response:\n{response}")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def batch_inference(self, examples: List[Dict[str, str]], **kwargs) -> List[str]:
        """
        Run batch inference on multiple examples.
        
        Args:
            examples: List of examples with 'instruction' and optional 'input'
            **kwargs: Generation parameters
            
        Returns:
            List of generated responses
        """
        responses = []
        
        for i, example in enumerate(examples):
            logger.info(f"Processing example {i+1}/{len(examples)}")
            
            instruction = example.get("instruction", "")
            input_text = example.get("input", "")
            
            response = self.chat(instruction, input_text, **kwargs)
            responses.append(response)
        
        return responses


def main():
    """Main function for inference."""
    parser = argparse.ArgumentParser(description="LLaMA Inference")
    
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to base model or model name")
    parser.add_argument("--adapter-path", type=str, default=None,
                        help="Path to LoRA adapter")
    parser.add_argument("--use-4bit", action="store_true", default=True,
                        help="Use 4-bit quantization")
    parser.add_argument("--no-4bit", dest="use_4bit", action="store_false",
                        help="Disable 4-bit quantization")
    
    # Generation parameters
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Top-p sampling")
    parser.add_argument("--top-k", type=int, default=50,
                        help="Top-k sampling")
    
    # Mode selection
    parser.add_argument("--interactive", action="store_true", default=True,
                        help="Start interactive chat")
    parser.add_argument("--instruction", type=str, default=None,
                        help="Single instruction for one-shot inference")
    parser.add_argument("--input", type=str, default="",
                        help="Input text for single instruction")
    parser.add_argument("--batch-file", type=str, default=None,
                        help="JSON file with batch examples")
    
    args = parser.parse_args()
    
    # Initialize inference engine
    inference = LlamaInference(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        use_4bit=args.use_4bit
    )
    
    # Setup generation config
    inference.setup_generation_config(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k
    )
    
    # Run inference based on mode
    if args.instruction:
        # Single instruction mode
        logger.info("Running single instruction inference")
        response = inference.chat(args.instruction, args.input)
        print(f"\n🎯 Response:\n{response}")
        
    elif args.batch_file:
        # Batch inference mode
        logger.info(f"Running batch inference from {args.batch_file}")
        
        with open(args.batch_file, 'r') as f:
            examples = json.load(f)
        
        responses = inference.batch_inference(examples)
        
        # Save results
        results = []
        for example, response in zip(examples, responses):
            results.append({
                "instruction": example.get("instruction", ""),
                "input": example.get("input", ""),
                "response": response
            })
        
        output_file = args.batch_file.replace('.json', '_results.json')
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {output_file}")
        
    else:
        # Interactive mode
        inference.interactive_chat()


if __name__ == "__main__":
    main()