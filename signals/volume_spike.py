"""
Volume Spike Detector — identifies abnormal volume surges that often precede large moves.

Edge: Sudden volume spikes (3σ+ above rolling average) at key price levels
often signal institutional activity, liquidation cascades, or breakout momentum.
Combined with direction, this identifies high-probability trade setups.
"""

import logging
import time
from dataclasses import dataclass
from collections import deque

from config.settings import settings
from data.data_store import DataStore

logger = logging.getLogger(__name__)


@dataclass
class VolumeSpikeSignal:
    """A volume spike trading signal."""
    symbol: str
    timestamp: float
    zscore: float                # How many σ above mean
    current_volume: float        # Volume in current window (USD)
    mean_volume: float           # Rolling mean volume (USD)
    std_volume: float            # Rolling stddev
    buy_ratio: float             # Fraction of volume that's buys (0-1)
    direction: str               # "LONG", "SHORT", or "NEUTRAL"
    strength: float              # 0-1
    spike_type: str              # "BREAKOUT", "ABSORPTION", "CAPITULATION"
    price: float

    @property
    def is_active(self) -> bool:
        return self.direction != "NEUTRAL"


class VolumeSpikeDetector:
    """
    Detects volume spikes and classifies them.
    
    Spike types:
    - BREAKOUT: Volume spike + price moving strongly in one direction
    - ABSORPTION: Volume spike + price NOT moving much (big player absorbing)  
    - CAPITULATION: Extreme volume + strong sell pressure (potential reversal)
    """

    def __init__(self, data_store: DataStore):
        self.store = data_store
        self.cfg = settings.signals
        # Track price at spike start to measure post-spike movement
        self._spike_start_prices: dict[str, float] = {}
        self._last_spike_time: dict[str, float] = {}
        # Cooldown to avoid repeated signals
        self._cooldown_seconds = 30

    def analyze_symbol(self, symbol: str) -> VolumeSpikeSignal:
        """Analyze volume for a single symbol."""
        sym_data = self.store.symbols.get(symbol)
        if not sym_data:
            return self._neutral_signal(symbol)

        # Get volume statistics
        vol_stats = sym_data.get_volume_stats(
            window_seconds=self.cfg.volume_spike_window * 60
        )

        if vol_stats["count"] < 30:  # Need enough data
            return self._neutral_signal(symbol)

        zscore = vol_stats["zscore"]
        threshold = self.cfg.volume_spike_stddev  # default 3.0

        # Check cooldown
        now = time.time()
        last_spike = self._last_spike_time.get(symbol, 0)
        if now - last_spike < self._cooldown_seconds:
            return self._neutral_signal(symbol)

        if abs(zscore) < threshold:
            return self._neutral_signal(symbol)

        # Volume spike detected! Analyze direction and type
        flow = sym_data.get_trade_flow(window_seconds=10)  # Last 10 seconds
        total = flow["total_volume"]
        buy_ratio = flow["buy_volume"] / total if total > 0 else 0.5
        delta = flow["delta"]

        # Determine direction from buy/sell pressure
        if buy_ratio > 0.65:
            direction = "LONG"
        elif buy_ratio < 0.35:
            direction = "SHORT"
        else:
            direction = "NEUTRAL"  # Volume spike but no clear direction

        # Strength based on z-score magnitude
        strength = min((abs(zscore) - threshold) / threshold, 1.0)

        # Classify spike type
        spike_type = self._classify_spike(sym_data, zscore, buy_ratio, delta)

        # Record spike
        self._last_spike_time[symbol] = now
        self._spike_start_prices[symbol] = sym_data.last_price

        signal = VolumeSpikeSignal(
            symbol=symbol,
            timestamp=now,
            zscore=zscore,
            current_volume=vol_stats["current"],
            mean_volume=vol_stats["mean"],
            std_volume=vol_stats["std"],
            buy_ratio=buy_ratio,
            direction=direction,
            strength=strength,
            spike_type=spike_type,
            price=sym_data.last_price,
        )

        if signal.is_active:
            logger.info(
                f"🔊 VOLUME SPIKE: {symbol} Z={zscore:+.1f} "
                f"Type={spike_type} Dir={direction} "
                f"BuyRatio={buy_ratio:.0%}"
            )

        return signal

    def _classify_spike(
        self, sym_data, zscore: float, buy_ratio: float, delta: float
    ) -> str:
        """
        Classify the type of volume spike.
        """
        ob = sym_data.order_book
        price_change_pct = 0

        # Check recent price movement from trades
        if len(sym_data.recent_trades) > 50:
            trades = list(sym_data.recent_trades)
            recent_price = trades[-1].price
            older_price = trades[-min(50, len(trades))].price
            if older_price > 0:
                price_change_pct = ((recent_price - older_price) / older_price) * 100

        # CAPITULATION: Extreme sell volume + big drop
        if buy_ratio < 0.25 and abs(zscore) > 5 and price_change_pct < -0.3:
            return "CAPITULATION"

        # ABSORPTION: High volume but price barely moved (big player absorbing)
        if abs(price_change_pct) < 0.05 and abs(zscore) > 3:
            return "ABSORPTION"

        # BREAKOUT: Volume spike + directional price movement
        return "BREAKOUT"

    def _neutral_signal(self, symbol: str) -> VolumeSpikeSignal:
        return VolumeSpikeSignal(
            symbol=symbol,
            timestamp=time.time(),
            zscore=0, current_volume=0, mean_volume=0,
            std_volume=0, buy_ratio=0.5,
            direction="NEUTRAL", strength=0,
            spike_type="NONE", price=0,
        )

    def scan_all(self) -> list[VolumeSpikeSignal]:
        """Scan all symbols for volume spikes."""
        signals = []
        for symbol in self.store.symbols:
            signal = self.analyze_symbol(symbol)
            if signal.is_active:
                signals.append(signal)
        return signals
