"""
AI Analyzer — orchestrates Gemini AI analysis for trade candidate filtering.

Pipeline: Quantitative signals → AI filter → Approved/Rejected trades
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Optional

from ai.gemini_client import GeminiClient
from ai.prompts import (
    SYSTEM_INSTRUCTION,
    format_trade_filter,
    format_scan_analysis,
    format_spoof_detection,
)
from signals.aggregator import TradeCandidate
from data.data_store import DataStore

logger = logging.getLogger(__name__)


@dataclass
class AIVerdict:
    """Result of AI analysis on a trade candidate."""
    symbol: str
    verdict: str                # "APPROVE", "REJECT", "HOLD"
    confidence: str             # "HIGH", "MEDIUM", "LOW"
    reasoning: str
    risk_note: str
    suggested_entry: Optional[float] = None
    suggested_sl: Optional[float] = None
    suggested_tp: Optional[float] = None
    raw_response: str = ""
    latency_ms: float = 0.0

    @property
    def is_approved(self) -> bool:
        return self.verdict == "APPROVE"


class AIAnalyzer:
    """
    Orchestrates AI analysis for the trading system.
    
    Uses Gemini as a smart filter:
    1. Trade candidates are scored by quantitative signals first
    2. Only candidates above a threshold are sent to AI
    3. AI validates/rejects based on contextual reasoning
    4. Only AI-approved trades go to execution
    """

    def __init__(self, data_store: DataStore):
        self.store = data_store
        self.client = GeminiClient()
        self._verdicts: dict[str, AIVerdict] = {}
        self._analysis_count = 0

    @property
    def is_available(self) -> bool:
        return self.client.is_available

    async def filter_candidate(self, candidate: TradeCandidate) -> AIVerdict:
        """
        Send a single trade candidate through AI analysis.
        Returns an AIVerdict with APPROVE/REJECT/HOLD.
        """
        if not self.is_available:
            # If AI is not available, auto-approve high-confidence candidates
            logger.debug(f"AI unavailable, auto-pass for {candidate.symbol}")
            return AIVerdict(
                symbol=candidate.symbol,
                verdict="APPROVE" if candidate.confidence == "HIGH" else "HOLD",
                confidence=candidate.confidence,
                reasoning="AI unavailable — auto-pass based on quantitative score",
                risk_note="No AI risk assessment available",
            )

        prompt = format_trade_filter(candidate)
        start = time.time()

        response = await self.client.analyze(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
        )

        latency = (time.time() - start) * 1000
        self._analysis_count += 1

        if not response:
            logger.warning(f"AI returned no response for {candidate.symbol}")
            return AIVerdict(
                symbol=candidate.symbol,
                verdict="HOLD",
                confidence="LOW",
                reasoning="AI returned no response",
                risk_note="Unable to assess risk",
                latency_ms=latency,
            )

        # Parse the structured response
        verdict = self._parse_verdict(candidate.symbol, response, latency)
        self._verdicts[candidate.symbol] = verdict

        logger.info(
            f"AI Verdict for {candidate.symbol}: {verdict.verdict} "
            f"({verdict.confidence}) [{latency:.0f}ms]"
        )

        return verdict

    async def analyze_scan(
        self, candidates: list[TradeCandidate], n_symbols: int
    ) -> Optional[str]:
        """
        Send a full scan summary to AI for multi-symbol analysis.
        Returns the AI's recommended best trade.
        """
        if not self.is_available or not candidates:
            return None

        n_liqs = len(self.store.get_recent_liquidations(300))
        prompt = format_scan_analysis(candidates, n_symbols, n_liqs)

        response = await self.client.analyze(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
        )

        return response

    async def check_spoof(self, symbol: str) -> Optional[str]:
        """
        Run spoof detection analysis on a symbol's order book.
        """
        if not self.is_available:
            return None

        sym_data = self.store.symbols.get(symbol)
        if not sym_data:
            return None

        prompt = format_spoof_detection(symbol, sym_data.order_book)

        response = await self.client.analyze(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
        )

        return response

    def _parse_verdict(self, symbol: str, response: str, latency: float) -> AIVerdict:
        """Parse the structured AI response into an AIVerdict."""
        verdict = "HOLD"
        confidence = "LOW"
        reasoning = ""
        risk_note = ""
        entry = None
        sl = None
        tp = None

        for line in response.split("\n"):
            line = line.strip()
            if line.startswith("VERDICT:"):
                v = line.split(":", 1)[1].strip().upper()
                if v in ("APPROVE", "REJECT", "HOLD"):
                    verdict = v
            elif line.startswith("CONFIDENCE:"):
                c = line.split(":", 1)[1].strip().upper()
                if c in ("HIGH", "MEDIUM", "LOW"):
                    confidence = c
            elif line.startswith("REASONING:"):
                reasoning = line.split(":", 1)[1].strip()
            elif line.startswith("RISK:"):
                risk_note = line.split(":", 1)[1].strip()
            elif line.startswith("SUGGESTED_ENTRY:"):
                try:
                    val = line.split(":", 1)[1].strip()
                    if val.lower() not in ("current", "skip", "n/a"):
                        entry = float(val.replace("$", "").replace(",", ""))
                except (ValueError, IndexError):
                    pass
            elif line.startswith("SUGGESTED_SL:"):
                try:
                    val = line.split(":", 1)[1].strip()
                    if val.lower() not in ("skip", "n/a"):
                        sl = float(val.replace("$", "").replace(",", ""))
                except (ValueError, IndexError):
                    pass
            elif line.startswith("SUGGESTED_TP:"):
                try:
                    val = line.split(":", 1)[1].strip()
                    if val.lower() not in ("skip", "n/a"):
                        tp = float(val.replace("$", "").replace(",", ""))
                except (ValueError, IndexError):
                    pass

        return AIVerdict(
            symbol=symbol,
            verdict=verdict,
            confidence=confidence,
            reasoning=reasoning,
            risk_note=risk_note,
            suggested_entry=entry,
            suggested_sl=sl,
            suggested_tp=tp,
            raw_response=response,
            latency_ms=latency,
        )

    def get_stats(self) -> dict:
        """Get AI analysis statistics."""
        stats = self.client.get_stats()
        stats["analysis_count"] = self._analysis_count
        stats["cached_verdicts"] = len(self._verdicts)
        return stats
