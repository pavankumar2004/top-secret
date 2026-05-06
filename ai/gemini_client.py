"""
Gemini AI Client — wrapper for Google's Gemini API with rate limiting and cost tracking.
Used as an intelligent filter for trade candidates, NOT as a price predictor.
"""

import asyncio
import logging
import time
from typing import Optional
from collections import deque

from config.settings import settings

logger = logging.getLogger(__name__)

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    logger.warning("google-genai not installed. AI features disabled.")


class GeminiClient:
    """
    Async wrapper around Google Gemini API.
    Handles rate limiting, cost tracking, and error recovery.
    """

    def __init__(self):
        self.cfg = settings.gemini
        self._client = None
        self._call_times: deque[float] = deque(maxlen=100)
        self._total_calls = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._daily_cost_usd = 0.0
        self._day_start = time.time()

    def _ensure_client(self):
        if self._client is None:
            if not GENAI_AVAILABLE:
                raise RuntimeError("google-genai package not installed")
            if not self.cfg.api_key:
                raise RuntimeError("GEMINI_API_KEY not set in environment")
            self._client = genai.Client(api_key=self.cfg.api_key)
            logger.info(f"Gemini client initialized (model: {self.cfg.model})")

    def _check_rate_limit(self):
        """Enforce rate limiting."""
        now = time.time()
        # Remove calls older than 60 seconds
        while self._call_times and self._call_times[0] < now - 60:
            self._call_times.popleft()
        
        if len(self._call_times) >= self.cfg.rate_limit:
            wait_time = 60 - (now - self._call_times[0])
            if wait_time > 0:
                logger.warning(f"Rate limit reached. Would need to wait {wait_time:.1f}s")
                raise RuntimeError(f"Rate limit: {self.cfg.rate_limit} calls/min exceeded")

    def _check_daily_cost(self):
        """Enforce daily cost limit."""
        now = time.time()
        # Reset daily counter
        if now - self._day_start > 86400:
            self._daily_cost_usd = 0.0
            self._day_start = now
        
        if self._daily_cost_usd >= self.cfg.max_daily_cost_usd:
            raise RuntimeError(
                f"Daily cost limit reached: ${self._daily_cost_usd:.2f} / ${self.cfg.max_daily_cost_usd:.2f}"
            )

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost in USD (approximate for Gemini 2.5 Pro)."""
        # Gemini 2.5 Pro pricing (approximate)
        input_cost = (input_tokens / 1_000_000) * 1.25   # $1.25/M input tokens
        output_cost = (output_tokens / 1_000_000) * 10.0  # $10/M output tokens
        return input_cost + output_cost

    async def analyze(self, prompt: str, system_instruction: str = "") -> Optional[str]:
        """
        Send a prompt to Gemini and get a response.
        
        Args:
            prompt: The user prompt / data to analyze
            system_instruction: System-level instruction for the model
            
        Returns:
            Response text, or None if failed
        """
        self._ensure_client()
        self._check_rate_limit()
        self._check_daily_cost()

        try:
            self._call_times.append(time.time())
            self._total_calls += 1

            config = types.GenerateContentConfig(
                max_output_tokens=self.cfg.max_tokens,
                temperature=0.3,  # Low temp for analytical tasks
            )
            if system_instruction:
                config.system_instruction = system_instruction

            # Run in executor to avoid blocking the event loop
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._client.models.generate_content(
                    model=self.cfg.model,
                    contents=prompt,
                    config=config,
                )
            )

            # Track usage
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                meta = response.usage_metadata
                input_tok = getattr(meta, 'prompt_token_count', 0) or 0
                output_tok = getattr(meta, 'candidates_token_count', 0) or 0
                self._total_input_tokens += input_tok
                self._total_output_tokens += output_tok
                cost = self._estimate_cost(input_tok, output_tok)
                self._daily_cost_usd += cost
                logger.debug(
                    f"Gemini call: {input_tok} in / {output_tok} out / ${cost:.4f}"
                )

            if response.text:
                return response.text
            else:
                logger.warning("Gemini returned empty response")
                return None

        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return None

    def get_stats(self) -> dict:
        """Get usage statistics."""
        return {
            "total_calls": self._total_calls,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "daily_cost_usd": round(self._daily_cost_usd, 4),
            "daily_limit_usd": self.cfg.max_daily_cost_usd,
            "rate_calls_last_min": len(self._call_times),
            "rate_limit": self.cfg.rate_limit,
        }

    @property
    def is_available(self) -> bool:
        """Check if AI is configured and available."""
        return GENAI_AVAILABLE and bool(self.cfg.api_key)
