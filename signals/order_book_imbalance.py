"""
Order Book Imbalance (OBI) Signal — detects directional pressure from bid/ask asymmetry.

Edge: When buy-side liquidity significantly outweighs sell-side (or vice versa),
price tends to move toward the heavier side in the next few seconds/minutes.

Signal strength: OBI ranges from -1 (all asks) to +1 (all bids).
Thresholds are configurable in settings.
"""

import logging
import time
from dataclasses import dataclass
from collections import deque

from config.settings import settings
from data.data_store import DataStore, SymbolData

logger = logging.getLogger(__name__)


@dataclass
class OBISignal:
    """An OBI-based trading signal."""
    symbol: str
    timestamp: float
    obi_10: float           # Imbalance at 10 levels
    obi_20: float           # Imbalance at 20 levels
    direction: str          # "LONG", "SHORT", or "NEUTRAL"
    strength: float         # 0-1, how strong the signal is
    bid_total: float        # Total bid quantity
    ask_total: float        # Total ask quantity
    mid_price: float
    confidence: str         # "LOW", "MEDIUM", "HIGH"

    @property
    def is_active(self) -> bool:
        return self.direction != "NEUTRAL"


class OBIDetector:
    """
    Detects order book imbalance signals.
    
    Tracks OBI history per symbol to detect:
    1. Threshold crossings (OBI exceeds configurable threshold)
    2. OBI trends (sustained imbalance over time)
    3. OBI divergence (OBI says one thing, price moves the other way)
    """

    def __init__(self, data_store: DataStore):
        self.store = data_store
        self.cfg = settings.signals
        # History for trend detection (last 60 readings per symbol)
        self._history: dict[str, deque[tuple[float, float]]] = {}  # symbol -> deque of (timestamp, obi)
        self._last_signals: dict[str, OBISignal] = {}

    def _get_history(self, symbol: str) -> deque:
        if symbol not in self._history:
            self._history[symbol] = deque(maxlen=120)  # ~2 min at 1 reading/sec
        return self._history[symbol]

    def analyze_symbol(self, symbol: str) -> OBISignal:
        """Analyze OBI for a single symbol and generate signal."""
        sym_data = self.store.symbols.get(symbol)
        if not sym_data:
            return self._neutral_signal(symbol)

        ob = sym_data.order_book
        if not ob.bids or not ob.asks:
            return self._neutral_signal(symbol)

        obi_10 = ob.imbalance(10)
        obi_20 = ob.imbalance(20)
        now = time.time()

        # Track history
        history = self._get_history(symbol)
        history.append((now, obi_20))

        # Calculate bid/ask totals for context
        bid_total = sum(b.quantity * b.price for b in ob.bids[:20])  # in USD
        ask_total = sum(a.quantity * a.price for a in ob.asks[:20])

        # Determine direction and strength
        threshold = self.cfg.obi_threshold  # default 0.35
        direction = "NEUTRAL"
        strength = 0.0

        if obi_20 > threshold:
            direction = "LONG"
            # Strength scales from 0 at threshold to 1 at OBI=1.0
            strength = min((obi_20 - threshold) / (1.0 - threshold), 1.0)
        elif obi_20 < -threshold:
            direction = "SHORT"
            strength = min((abs(obi_20) - threshold) / (1.0 - threshold), 1.0)

        # Determine confidence based on multiple factors
        confidence = self._assess_confidence(symbol, obi_10, obi_20, history)

        signal = OBISignal(
            symbol=symbol,
            timestamp=now,
            obi_10=obi_10,
            obi_20=obi_20,
            direction=direction,
            strength=strength,
            bid_total=bid_total,
            ask_total=ask_total,
            mid_price=ob.mid_price,
            confidence=confidence,
        )

        self._last_signals[symbol] = signal
        return signal

    def _assess_confidence(
        self, symbol: str, obi_10: float, obi_20: float, history: deque
    ) -> str:
        """
        Assess signal confidence based on:
        1. Agreement between OBI-10 and OBI-20 (inner vs outer book)
        2. Sustained direction (trend in history)
        3. Magnitude of imbalance
        """
        score = 0

        # Factor 1: Inner/outer agreement
        # If both OBI-10 and OBI-20 point same direction strongly, higher confidence
        if (obi_10 > 0 and obi_20 > 0) or (obi_10 < 0 and obi_20 < 0):
            score += 1
            if abs(obi_10) > abs(obi_20):  # Inner book even more extreme = very confident
                score += 1

        # Factor 2: Sustained trend (last 10 readings)
        if len(history) >= 10:
            recent = [h[1] for h in list(history)[-10:]]
            avg_recent = sum(recent) / len(recent)
            if abs(avg_recent) > self.cfg.obi_threshold * 0.7:
                score += 1
                # Check if all readings agree on direction
                all_positive = all(r > 0 for r in recent)
                all_negative = all(r < 0 for r in recent)
                if all_positive or all_negative:
                    score += 1

        # Factor 3: Magnitude
        if abs(obi_20) > 0.6:
            score += 1

        if score >= 4:
            return "HIGH"
        elif score >= 2:
            return "MEDIUM"
        else:
            return "LOW"

    def _neutral_signal(self, symbol: str) -> OBISignal:
        return OBISignal(
            symbol=symbol,
            timestamp=time.time(),
            obi_10=0, obi_20=0,
            direction="NEUTRAL",
            strength=0, bid_total=0, ask_total=0,
            mid_price=0, confidence="LOW",
        )

    def scan_all(self) -> list[OBISignal]:
        """Scan all tracked symbols and return active signals."""
        signals = []
        for symbol in self.store.symbols:
            signal = self.analyze_symbol(symbol)
            if signal.is_active:
                signals.append(signal)
        return signals

    def get_all_readings(self) -> list[OBISignal]:
        """Get OBI readings for all symbols (including neutral)."""
        return [self.analyze_symbol(s) for s in self.store.symbols]
