"""
Liquidation Cascade Detector — identifies forced liquidation events on Binance Futures.

Edge: When leveraged positions get liquidated, they create forced selling/buying
that cascades into more liquidations. Detecting the start of a cascade lets you
ride the momentum of forced orders.
"""

import logging
import time
from dataclasses import dataclass
from collections import deque

from config.settings import settings
from data.data_store import DataStore

logger = logging.getLogger(__name__)


@dataclass
class LiquidationSignal:
    """A liquidation cascade trading signal."""
    symbol: str
    timestamp: float
    long_liq_volume: float      # USD volume of long liquidations
    short_liq_volume: float     # USD volume of short liquidations
    total_liq_volume: float
    liq_count: int              # Number of liquidation events
    dominant_side: str          # "LONGS" or "SHORTS" being liquidated
    direction: str              # Trade direction: opposite of liquidated side
    strength: float             # 0-1
    is_cascade: bool            # True if volume exceeds cascade threshold

    @property
    def is_active(self) -> bool:
        return self.is_cascade and self.direction != "NEUTRAL"


class LiquidationDetector:
    """
    Detects liquidation cascades from the forceOrder stream.
    
    Strategy: When longs are being liquidated en masse → SHORT
              When shorts are being liquidated en masse → LONG
              (ride the cascade momentum)
    """

    def __init__(self, data_store: DataStore):
        self.store = data_store
        self.cfg = settings.signals
        self._baseline_volumes: dict[str, deque[float]] = {}
        self._cooldown_seconds = 60
        self._last_signal_time: dict[str, float] = {}

    def analyze(self, window_seconds: int = 120) -> list[LiquidationSignal]:
        """
        Analyze recent liquidations across all symbols.
        """
        now = time.time()
        cutoff = now - window_seconds
        liqs = [l for l in self.store.liquidations if l["timestamp"] >= cutoff]

        if not liqs:
            return []

        # Group by symbol
        by_symbol: dict[str, list[dict]] = {}
        for l in liqs:
            sym = l["symbol"]
            if sym not in by_symbol:
                by_symbol[sym] = []
            by_symbol[sym].append(l)

        signals = []
        for symbol, symbol_liqs in by_symbol.items():
            # Check cooldown
            last = self._last_signal_time.get(symbol, 0)
            if now - last < self._cooldown_seconds:
                continue

            long_vol = sum(l["notional"] for l in symbol_liqs if l["side"] == "SELL")   # SELL = long liquidated
            short_vol = sum(l["notional"] for l in symbol_liqs if l["side"] == "BUY")   # BUY = short liquidated
            total = long_vol + short_vol
            count = len(symbol_liqs)

            # Need meaningful volume to consider
            if total < 50_000:  # Less than $50K total, not significant
                continue

            # Determine dominant side
            if long_vol > short_vol * 2:
                dominant_side = "LONGS"
                direction = "SHORT"  # Ride the cascade
            elif short_vol > long_vol * 2:
                dominant_side = "SHORTS"
                direction = "LONG"
            else:
                dominant_side = "MIXED"
                direction = "NEUTRAL"

            # Calculate if this is a cascade (spike above normal)
            multiplier = self.cfg.liquidation_spike_multiplier
            baseline = self._get_baseline(symbol)
            is_cascade = total > baseline * multiplier if baseline > 0 else count >= 5

            # Strength based on volume relative to baseline
            strength = min(total / (baseline * multiplier * 2), 1.0) if baseline > 0 else min(count / 10, 1.0)

            signal = LiquidationSignal(
                symbol=symbol,
                timestamp=now,
                long_liq_volume=long_vol,
                short_liq_volume=short_vol,
                total_liq_volume=total,
                liq_count=count,
                dominant_side=dominant_side,
                direction=direction,
                strength=strength,
                is_cascade=is_cascade,
            )

            if signal.is_active:
                self._last_signal_time[symbol] = now
                logger.warning(
                    f"🔥 LIQUIDATION CASCADE: {symbol} "
                    f"{dominant_side} liquidated ${total:,.0f} "
                    f"({count} events) → {direction}"
                )

            signals.append(signal)

        return signals

    def _get_baseline(self, symbol: str) -> float:
        """Get baseline liquidation volume for a symbol."""
        if symbol not in self._baseline_volumes:
            self._baseline_volumes[symbol] = deque(maxlen=100)
        
        history = self._baseline_volumes[symbol]
        if len(history) < 5:
            return 100_000  # Default $100K baseline
        
        return sum(history) / len(history)

    def scan_all(self) -> list[LiquidationSignal]:
        """Scan for active liquidation cascade signals."""
        all_signals = self.analyze()
        return [s for s in all_signals if s.is_active]
