"""
LLM Provider Abstraction for GenCHiP Code Generation
Supports: Gemini, OpenAI, Anthropic
"""
from abc import ABC, abstractmethod
from typing import Dict, Optional
import os


class LLMProvider(ABC):
    """Abstract base class for LLM code generation."""
    
    @abstractmethod
    def generate_code(self, prompt: str, temperature: float = 0.0) -> str:
        """Generate Python code from prompt."""
        pass
    
    @abstractmethod
    def get_cost_info(self) -> Dict[str, float]:
        """Return cost information."""
        pass


from google import genai
import os

class GeminiProvider(LLMProvider):
    def __init__(self, model="gemini-2.0-flash"):
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key is None:
            raise RuntimeError("GEMINI_API_KEY not set")

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.model_name = model

    def generate_code(self, prompt: str, temperature: float = 0.0) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "temperature": temperature,
                "max_output_tokens": 2048,
            },
        )
        return response.text

    def get_cost_info(self) -> Dict[str, float]:
        return {
            "input_cost_per_1k": 0.0,
            "output_cost_per_1k": 0.0,
            "context_window": 1_000_000,
        }




class OpenAIProvider(LLMProvider):
    """OpenAI GPT-4 provider (paper's original choice)."""
    
    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None):
        """
        Initialize OpenAI provider.
        
        Args:
            model: OpenAI model name
            api_key: API key (or from OPENAI_API_KEY env var)
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai not installed. "
                "Install with: pip install openai"
            )
        
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        
        print(f"✓ OpenAI provider initialized: {model}")
    
    def generate_code(self, prompt: str, temperature: float = 0.0) -> str:
        """Generate code using OpenAI."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=2048
        )
        
        return response.choices[0].message.content
    
    def get_cost_info(self) -> Dict[str, float]:
        """OpenAI pricing (gpt-4o-mini)."""
        return {
            "input_cost_per_1k": 0.00015,  # $0.15 per 1M tokens
            "output_cost_per_1k": 0.0006,  # $0.60 per 1M tokens
            "context_window": 128_000,
        }


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider."""
    
    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: Optional[str] = None):
        """
        Initialize Anthropic provider.
        
        Args:
            model: Claude model name
            api_key: API key (or from ANTHROPIC_API_KEY env var)
        """
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError(
                "anthropic not installed. "
                "Install with: pip install anthropic"
            )
        
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.client = Anthropic(api_key=api_key)
        self.model = model
        
        print(f"✓ Anthropic provider initialized: {model}")
    
    def generate_code(self, prompt: str, temperature: float = 0.0) -> str:
        """Generate code using Claude."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}]
        )
        
        return response.content[0].text
    
    def get_cost_info(self) -> Dict[str, float]:
        """Anthropic pricing."""
        return {
            "input_cost_per_1k": 0.003,  # $3 per 1M tokens
            "output_cost_per_1k": 0.015,  # $15 per 1M tokens
            "context_window": 200_000,
        }


def create_llm_provider(
    provider: str = "gemini",
    model: Optional[str] = None,
    api_key: Optional[str] = None
) -> LLMProvider:
    """
    Factory function for LLM providers.
    
    Args:
        provider: One of ['gemini', 'openai', 'anthropic']
        model: Optional model override
        api_key: Optional API key override
    
    Returns:
        LLMProvider instance
    """
    providers = {
        "gemini": (GeminiProvider, "gemini-2.0-flash"),
        "openai": (OpenAIProvider, "gpt-4o-mini"),
        "anthropic": (AnthropicProvider, "claude-sonnet-4-20250514"),
    }
    
    if provider not in providers:
        raise ValueError(
            f"Unknown provider: {provider}. "
            f"Choose from {list(providers.keys())}"
        )
    
    provider_class, default_model = providers[provider]
    model = model or default_model
    
    if provider == "gemini":
        return provider_class(model=model)
    else:
        return provider_class(model=model, api_key=api_key)



print("✓ LLM Provider abstraction loaded")
