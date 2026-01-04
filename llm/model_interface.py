# Curiosity Modeling System - LLM Interface
# Phase 1: Proof of Concept
#
# Local LLM loading and generation with attention extraction

import logging
from typing import Optional, Generator
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread

from data.schemas import LLMResponseEvent, LLMAttentionEvent, timestamp_now
from config import get_config

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Result of LLM generation."""
    prompt: str
    response: str
    tokens: list[str]
    attention_weights: Optional[list] = None
    generation_time_ms: float = 0.0


class LLMInterface:
    """Interface for local LLM with attention extraction.
    
    Supports Llama 3.2, Phi-3-mini, and other HuggingFace models
    with attention weight access.
    """
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        """Initialize LLM interface.
        
        Args:
            model_name: HuggingFace model name (default from config)
            device: Device to use ('mps', 'cuda', 'cpu')
        """
        config = get_config()
        self.model_name = model_name or config.llm.model_name
        self.device = device or config.llm.device
        
        # Verify device availability
        if self.device == 'mps' and not torch.backends.mps.is_available():
            logger.warning("MPS not available, falling back to CPU")
            self.device = 'cpu'
        elif self.device == 'cuda' and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = 'cpu'
        
        self.model = None
        self.tokenizer = None
        self.is_loaded = False
        
        # Generation settings from config
        self.max_new_tokens = config.llm.max_new_tokens
        self.temperature = config.llm.temperature
        self.extract_attention = config.llm.extract_attention
        
        logger.info(f"LLMInterface initialized for {self.model_name} on {self.device}")
    
    def load_model(self) -> bool:
        """Load the model and tokenizer.
        
        Returns:
            True if loaded successfully
        """
        try:
            logger.info(f"Loading model: {self.model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            # Set padding token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with attention output enabled
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device != 'cpu' else torch.float32,
                device_map=self.device if self.device != 'mps' else None,
                trust_remote_code=True,
                output_attentions=True  # Enable attention output
            )
            
            # Move to device for MPS
            if self.device == 'mps':
                self.model = self.model.to(self.device)
            
            self.model.eval()
            self.is_loaded = True
            
            logger.info(f"Model loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.is_loaded = False
            return False
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        """Generate a response to the prompt.
        
        Args:
            prompt: User input prompt
            system_prompt: Optional system prompt
            
        Returns:
            GenerationResult with response and attention data
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        import time
        start_time = time.time()
        
        # Format prompt for chat models
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Apply chat template if available
        if hasattr(self.tokenizer, 'apply_chat_template'):
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            formatted_prompt = prompt
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        # Generate with attention output
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                output_attentions=self.extract_attention,
                return_dict_in_generate=True
            )
        
        # Decode response
        full_output = self.tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
        
        # Extract just the response (remove the prompt)
        response = full_output[len(formatted_prompt):].strip()
        
        # Get tokens
        response_tokens = self.tokenizer.tokenize(response)
        
        # Extract attention weights if available
        attention_weights = None
        if self.extract_attention and hasattr(outputs, 'attentions') and outputs.attentions:
            attention_weights = self._process_attention(outputs.attentions)
        
        generation_time = (time.time() - start_time) * 1000  # ms
        
        logger.info(f"Generated {len(response_tokens)} tokens in {generation_time:.0f}ms")
        
        return GenerationResult(
            prompt=prompt,
            response=response,
            tokens=response_tokens,
            attention_weights=attention_weights,
            generation_time_ms=generation_time
        )
    
    def generate_stream(self, prompt: str, system_prompt: Optional[str] = None) -> Generator[str, None, None]:
        """Generate response with streaming output.
        
        Args:
            prompt: User input prompt
            system_prompt: Optional system prompt
            
        Yields:
            Response tokens as they are generated
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Format prompt
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        if hasattr(self.tokenizer, 'apply_chat_template'):
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            formatted_prompt = prompt
        
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt"
        ).to(self.device)
        
        # Set up streamer
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )
        
        # Generate in background thread
        generation_kwargs = dict(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            streamer=streamer
        )
        
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        # Yield tokens as they come
        for text in streamer:
            yield text
        
        thread.join()
    
    def extract_attention_for_text(self, text: str) -> dict:
        """Extract attention weights for a given text.
        
        This is useful for analyzing attention on existing text
        (e.g., the LLM's own response).
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with attention data
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded.")
        
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_attentions=True
            )
        
        tokens = self.tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
        
        return {
            "num_layers": len(outputs.attentions),
            "num_heads": outputs.attentions[0].shape[1],
            "tokens": tokens,
            "attention_weights": self._process_attention(outputs.attentions)
        }
    
    def _process_attention(self, attentions: tuple) -> list:
        """Process attention tensors into serializable format.
        
        Args:
            attentions: Tuple of attention tensors from model
            
        Returns:
            List of attention weight arrays (aggregated across heads)
        """
        try:
            # attentions is tuple of (batch, heads, seq, seq) for each layer
            processed = []
            
            for layer_idx, layer_attention in enumerate(attentions):
                # Average across heads for simplicity
                # Shape: (batch, seq, seq)
                avg_attention = layer_attention.mean(dim=1)
                
                # Get last token's attention (what it attended to)
                # Shape: (seq,)
                last_token_attention = avg_attention[0, -1, :].cpu().numpy().tolist()
                
                processed.append({
                    'layer': layer_idx,
                    'attention': last_token_attention
                })
            
            return processed
            
        except Exception as e:
            logger.error(f"Failed to process attention: {e}")
            return []
    
    def get_aggregated_attention(self, attention_data: list) -> list[float]:
        """Aggregate attention across all layers.
        
        Args:
            attention_data: List of layer attention dicts
            
        Returns:
            Single attention distribution averaged across layers
        """
        if not attention_data:
            return []
        
        # Stack all layer attentions and average
        import numpy as np
        
        arrays = [layer['attention'] for layer in attention_data]
        if not arrays:
            return []
        
        # Ensure same length (pad if needed)
        max_len = max(len(a) for a in arrays)
        padded = [a + [0.0] * (max_len - len(a)) for a in arrays]
        
        aggregated = np.mean(padded, axis=0)
        return aggregated.tolist()
    
    def create_response_event(self, result: GenerationResult) -> LLMResponseEvent:
        """Create an LLM response event from generation result.
        
        Args:
            result: GenerationResult from generate()
            
        Returns:
            LLMResponseEvent for logging
        """
        aggregated = []
        if result.attention_weights:
            aggregated = self.get_aggregated_attention(result.attention_weights)
        
        return LLMResponseEvent(
            timestamp=timestamp_now(),
            prompt=result.prompt,
            response=result.response,
            model_name=self.model_name,
            tokens=result.tokens,
            aggregated_attention=aggregated,
            full_attention=result.attention_weights,
            generation_time_ms=result.generation_time_ms
        )
    
    def unload_model(self):
        """Unload the model to free memory."""
        if self.model:
            del self.model
            self.model = None
        if self.tokenizer:
            del self.tokenizer
            self.tokenizer = None
        
        # Clear cache
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        elif self.device == 'mps':
            torch.mps.empty_cache()
        
        self.is_loaded = False
        logger.info("Model unloaded")
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'is_loaded': self.is_loaded,
            'max_new_tokens': self.max_new_tokens,
            'temperature': self.temperature,
            'extract_attention': self.extract_attention
        }
