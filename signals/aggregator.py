"""
Signal Aggregator — combines multiple signal sources into scored trade candidates.

This is the brain that weighs OBI, volume spikes, liquidation data, and trade flow
to produce a single ranked list of opportunities with composite scores.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from data.data_store import DataStore
from signals.order_book_imbalance import OBIDetector, OBISignal
from signals.volume_spike import VolumeSpikeDetector, VolumeSpikeSignal
from signals.liquidation import LiquidationDetector, LiquidationSignal

logger = logging.getLogger(__name__)


@dataclass
class TradeCandidate:
    """A scored trade opportunity ready for AI filtering and execution."""
    symbol: str
    timestamp: float
    direction: str              # "LONG" or "SHORT"
    composite_score: float      # 0-100, overall conviction
    price: float

    # Component signals
    obi_signal: Optional[OBISignal] = None
    volume_signal: Optional[VolumeSpikeSignal] = None
    liquidation_signal: Optional[LiquidationSignal] = None

    # Score breakdown
    obi_score: float = 0.0
    volume_score: float = 0.0
    flow_score: float = 0.0
    liquidation_score: float = 0.0
    confluence_bonus: float = 0.0

    # Trade flow context
    buy_volume_1m: float = 0.0
    sell_volume_1m: float = 0.0
    delta_1m: float = 0.0

    # Metadata
    reasons: list[str] = field(default_factory=list)
    confidence: str = "LOW"     # "LOW", "MEDIUM", "HIGH"

    @property
    def is_actionable(self) -> bool:
        """A candidate is actionable if score >= 40 and confidence >= MEDIUM."""
        return self.composite_score >= 40 and self.confidence in ("MEDIUM", "HIGH")


# ─── Scoring Weights ────────────────────────────────────────────────────────────
# These define how much each signal type contributes to the composite score.
# Total maximum = 100

WEIGHTS = {
    "obi": 30,            # Order book imbalance (max 30 points)
    "volume": 25,         # Volume spike (max 25 points)
    "flow": 20,           # Trade flow delta (max 20 points)
    "liquidation": 15,    # Liquidation cascade (max 15 points)
    "confluence": 10,     # Bonus for multiple signals agreeing (max 10 points)
}


class SignalAggregator:
    """
    Aggregates signals from all detectors into scored trade candidates.
    
    Scoring logic:
    1. Each signal type contributes up to its weight in points
    2. Signals must agree on direction to add to the score
    3. Conflicting signals cancel each other out
    4. Confluence bonus when 3+ signals agree
    """

    def __init__(self, data_store: DataStore):
        self.store = data_store
        self.obi_detector = OBIDetector(data_store)
        self.volume_detector = VolumeSpikeDetector(data_store)
        self.liquidation_detector = LiquidationDetector(data_store)
        self._candidates_history: list[TradeCandidate] = []

    def scan(self) -> list[TradeCandidate]:
        """
        Run all detectors, aggregate signals, and return scored candidates.
        Sorted by composite score (highest first).
        """
        candidates = []

        for symbol, sym_data in self.store.symbols.items():
            candidate = self._score_symbol(symbol)
            if candidate.composite_score > 0:
                candidates.append(candidate)

        # Sort by score
        candidates.sort(key=lambda c: c.composite_score, reverse=True)

        # Keep history
        self._candidates_history = candidates

        return candidates

    def _score_symbol(self, symbol: str) -> TradeCandidate:
        """Score a single symbol across all signal types."""
        sym_data = self.store.symbols.get(symbol)
        if not sym_data:
            return TradeCandidate(
                symbol=symbol, timestamp=time.time(),
                direction="NEUTRAL", composite_score=0, price=0,
            )

        now = time.time()
        price = sym_data.last_price

        # Gather signals
        obi_sig = self.obi_detector.analyze_symbol(symbol)
        vol_sig = self.volume_detector.analyze_symbol(symbol)

        # Liquidation signals are per-scan, get cached result
        liq_signals = self.liquidation_detector.analyze(window_seconds=120)
        liq_sig = next((l for l in liq_signals if l.symbol == symbol), None)

        # Trade flow
        flow = sym_data.get_trade_flow(window_seconds=60)

        # ─── Score each component ────────────────────────────────────────

        # Direction votes: track which direction each signal suggests
        direction_votes = {"LONG": 0, "SHORT": 0}
        reasons = []

        # 1. OBI Score (max 30)
        obi_score = 0.0
        if obi_sig.is_active:
            obi_score = obi_sig.strength * WEIGHTS["obi"]
            # Confidence multiplier
            conf_mult = {"LOW": 0.5, "MEDIUM": 0.8, "HIGH": 1.0}
            obi_score *= conf_mult.get(obi_sig.confidence, 0.5)
            direction_votes[obi_sig.direction] += 1
            reasons.append(
                f"OBI {obi_sig.direction} ({obi_sig.obi_20:+.3f}, {obi_sig.confidence})"
            )

        # 2. Volume Spike Score (max 25)
        volume_score = 0.0
        if vol_sig.is_active:
            volume_score = vol_sig.strength * WEIGHTS["volume"]
            # Spike type multiplier
            type_mult = {"BREAKOUT": 1.0, "CAPITULATION": 0.9, "ABSORPTION": 0.6}
            volume_score *= type_mult.get(vol_sig.spike_type, 0.7)
            direction_votes[vol_sig.direction] += 1
            reasons.append(
                f"VOL SPIKE {vol_sig.direction} (Z={vol_sig.zscore:+.1f}, {vol_sig.spike_type})"
            )

        # 3. Trade Flow Score (max 20)
        flow_score = 0.0
        delta = flow["delta"]
        total_vol = flow["total_volume"]
        if total_vol > 0:
            # Delta as fraction of total volume
            delta_ratio = abs(delta) / total_vol
            if delta_ratio > 0.3:  # Significant imbalance in trade flow
                flow_score = min(delta_ratio / 0.7, 1.0) * WEIGHTS["flow"]
                flow_dir = "LONG" if delta > 0 else "SHORT"
                direction_votes[flow_dir] += 1
                reasons.append(
                    f"FLOW {flow_dir} (delta=${delta:+,.0f}, ratio={delta_ratio:.0%})"
                )

        # 4. Liquidation Score (max 15)
        liquidation_score = 0.0
        if liq_sig and liq_sig.is_active:
            liquidation_score = liq_sig.strength * WEIGHTS["liquidation"]
            direction_votes[liq_sig.direction] += 1
            reasons.append(
                f"LIQ CASCADE {liq_sig.direction} ({liq_sig.dominant_side} rekt ${liq_sig.total_liq_volume:,.0f})"
            )

        # ─── Determine overall direction ────────────────────────────────

        long_votes = direction_votes["LONG"]
        short_votes = direction_votes["SHORT"]

        if long_votes > short_votes:
            direction = "LONG"
        elif short_votes > long_votes:
            direction = "SHORT"
        else:
            direction = "NEUTRAL"

        # If signals conflict, reduce scores
        if long_votes > 0 and short_votes > 0:
            # Conflicting signals: penalize
            conflict_penalty = 0.5
            obi_score *= conflict_penalty
            volume_score *= conflict_penalty
            flow_score *= conflict_penalty
            liquidation_score *= conflict_penalty
            reasons.append("⚠️ CONFLICTING SIGNALS")

        # 5. Confluence Bonus (max 10)
        confluence_bonus = 0.0
        agreeing = max(long_votes, short_votes)
        if agreeing >= 3:
            confluence_bonus = WEIGHTS["confluence"]
            reasons.append(f"✅ {agreeing}-way confluence")
        elif agreeing >= 2:
            confluence_bonus = WEIGHTS["confluence"] * 0.5
            reasons.append(f"✅ {agreeing}-way confluence")

        # ─── Composite Score ────────────────────────────────────────────

        composite = obi_score + volume_score + flow_score + liquidation_score + confluence_bonus

        # Set direction to NEUTRAL if score too low
        if composite < 10:
            direction = "NEUTRAL"

        # Confidence level
        if composite >= 70:
            confidence = "HIGH"
        elif composite >= 40:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        return TradeCandidate(
            symbol=symbol,
            timestamp=now,
            direction=direction,
            composite_score=round(composite, 1),
            price=price,
            obi_signal=obi_sig,
            volume_signal=vol_sig,
            liquidation_signal=liq_sig,
            obi_score=round(obi_score, 1),
            volume_score=round(volume_score, 1),
            flow_score=round(flow_score, 1),
            liquidation_score=round(liquidation_score, 1),
            confluence_bonus=round(confluence_bonus, 1),
            buy_volume_1m=flow["buy_volume"],
            sell_volume_1m=flow["sell_volume"],
            delta_1m=delta,
            reasons=reasons,
            confidence=confidence,
        )

    def get_actionable(self) -> list[TradeCandidate]:
        """Get only actionable candidates (score >= 40, confidence >= MEDIUM)."""
        candidates = self.scan()
        return [c for c in candidates if c.is_actionable]

    def get_summary(self) -> str:
        """Get a text summary of current signals for logging/AI."""
        candidates = self.scan()
        if not candidates:
            return "No signals detected across all monitored pairs."

        lines = ["=== SIGNAL SCAN ==="]
        for c in candidates[:10]:  # Top 10
            lines.append(
                f"{c.symbol:12s} | Score: {c.composite_score:5.1f} | "
                f"{c.direction:6s} | {c.confidence} | "
                f"OBI={c.obi_score:.0f} VOL={c.volume_score:.0f} "
                f"FLOW={c.flow_score:.0f} LIQ={c.liquidation_score:.0f}"
            )
            for r in c.reasons:
                lines.append(f"  → {r}")
        
        return "\n".join(lines)
