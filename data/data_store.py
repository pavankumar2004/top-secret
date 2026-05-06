"""
Data Store — in-memory store for real-time market data with optional SQLite persistence.
Maintains order books, recent trades, klines, and computed metrics for all tracked symbols.
"""

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OrderBookLevel:
    price: float
    quantity: float


@dataclass
class OrderBook:
    """Real-time order book for a symbol."""
    symbol: str
    bids: list[OrderBookLevel] = field(default_factory=list)  # sorted high to low
    asks: list[OrderBookLevel] = field(default_factory=list)  # sorted low to high
    last_update: float = 0.0
    update_id: int = 0

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 0.0

    @property
    def mid_price(self) -> float:
        if self.best_bid and self.best_ask:
            return (self.best_bid + self.best_ask) / 2
        return 0.0

    @property
    def spread(self) -> float:
        if self.best_bid and self.best_ask:
            return self.best_ask - self.best_bid
        return 0.0

    @property
    def spread_bps(self) -> float:
        """Spread in basis points."""
        if self.mid_price > 0:
            return (self.spread / self.mid_price) * 10000
        return 0.0

    def imbalance(self, levels: int = 10) -> float:
        """
        Calculate order book imbalance for top N levels.
        Returns value between -1 (all asks) and +1 (all bids).
        """
        bid_qty = sum(b.quantity for b in self.bids[:levels])
        ask_qty = sum(a.quantity for a in self.asks[:levels])
        total = bid_qty + ask_qty
        if total == 0:
            return 0.0
        return (bid_qty - ask_qty) / total


@dataclass
class Trade:
    """A single trade event."""
    symbol: str
    price: float
    quantity: float
    buyer_maker: bool  # True if the buyer is the maker (i.e. sell aggressor)
    timestamp: float
    trade_id: int = 0

    @property
    def is_buy(self) -> bool:
        """True if this was a buy (taker was buying)."""
        return not self.buyer_maker

    @property
    def notional(self) -> float:
        return self.price * self.quantity


@dataclass
class Kline:
    """A single candlestick."""
    symbol: str
    interval: str
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int
    quote_volume: float
    trades: int
    is_closed: bool


class SymbolData:
    """All real-time data for a single symbol."""

    def __init__(self, symbol: str, max_trades: int = 5000):
        self.symbol = symbol
        self.order_book = OrderBook(symbol=symbol)
        self.recent_trades: deque[Trade] = deque(maxlen=max_trades)
        self.klines_1m: deque[Kline] = deque(maxlen=120)  # last 2 hours of 1m candles
        self.last_price: float = 0.0
        self.volume_1m: float = 0.0  # rolling 1-minute volume
        self.funding_rate: float = 0.0
        self.open_interest: float = 0.0

        # Computed metrics (updated in real-time)
        self._trade_volumes: deque[float] = deque(maxlen=3600)  # per-second volumes for 1 hour
        self._trade_timestamps: deque[float] = deque(maxlen=3600)

    def update_order_book(self, data: dict):
        """Update order book from depth stream data."""
        self.order_book.bids = [
            OrderBookLevel(price=float(b[0]), quantity=float(b[1]))
            for b in data.get("b", data.get("bids", []))
        ]
        self.order_book.asks = [
            OrderBookLevel(price=float(a[0]), quantity=float(a[1]))
            for a in data.get("a", data.get("asks", []))
        ]
        self.order_book.last_update = time.time()
        self.order_book.update_id = data.get("u", data.get("lastUpdateId", 0))

        # Update last_price from mid_price if we don't have trade data yet
        if self.last_price == 0 and self.order_book.mid_price > 0:
            self.last_price = self.order_book.mid_price

    def add_trade(self, data: dict):
        """
        Add a trade from @trade or @aggTrade stream.
        
        @trade format:  {"t": id, "p": price, "q": qty, "m": buyer_maker, "T": timestamp, ...}
        @aggTrade:      {"a": id, "p": price, "q": qty, "m": buyer_maker, "T": timestamp, ...}
        Both use the same key names for price/qty/maker, just different ID field.
        """
        trade = Trade(
            symbol=self.symbol,
            price=float(data.get("p", 0)),
            quantity=float(data.get("q", 0)),
            buyer_maker=data.get("m", False),
            timestamp=float(data.get("T", data.get("E", time.time() * 1000))) / 1000,
            trade_id=data.get("t", data.get("a", 0)),
        )
        self.recent_trades.append(trade)
        self.last_price = trade.price

        # Track per-second volumes
        self._trade_volumes.append(trade.notional)
        self._trade_timestamps.append(trade.timestamp)

    def update_kline(self, data: dict):
        """Update kline from kline stream."""
        k = data.get("k", data)
        kline = Kline(
            symbol=self.symbol,
            interval=k.get("i", "1m"),
            open_time=k.get("t", 0),
            open=float(k.get("o", 0)),
            high=float(k.get("h", 0)),
            low=float(k.get("l", 0)),
            close=float(k.get("c", 0)),
            volume=float(k.get("v", 0)),
            close_time=k.get("T", 0),
            quote_volume=float(k.get("q", 0)),
            trades=int(k.get("n", 0)),
            is_closed=k.get("x", False),
        )

        # Update or append
        if self.klines_1m and self.klines_1m[-1].open_time == kline.open_time:
            self.klines_1m[-1] = kline
        else:
            self.klines_1m.append(kline)

        self.last_price = kline.close

    def get_volume_stats(self, window_seconds: int = 3600) -> dict:
        """
        Calculate volume statistics over the specified window.
        Returns mean, stddev, and current volume rate.
        """
        now = time.time()
        cutoff = now - window_seconds

        # Filter to window
        volumes = []
        for ts, vol in zip(self._trade_timestamps, self._trade_volumes):
            if ts >= cutoff:
                volumes.append(vol)

        if len(volumes) < 10:
            return {"mean": 0, "std": 0, "current": 0, "zscore": 0}

        vol_array = np.array(volumes)
        mean = float(np.mean(vol_array))
        std = float(np.std(vol_array))

        # Current volume rate (last 10 seconds)
        recent_cutoff = now - 10
        recent = [v for ts, v in zip(self._trade_timestamps, self._trade_volumes)
                  if ts >= recent_cutoff]
        current = sum(recent)

        zscore = (current - mean) / std if std > 0 else 0

        return {
            "mean": mean,
            "std": std,
            "current": current,
            "zscore": zscore,
            "count": len(volumes),
        }

    def get_trade_flow(self, window_seconds: int = 60) -> dict:
        """
        Analyze buy vs sell flow in the recent window.
        Returns buy/sell volume and delta.
        """
        now = time.time()
        cutoff = now - window_seconds

        buy_vol = 0.0
        sell_vol = 0.0

        for trade in reversed(self.recent_trades):
            if trade.timestamp < cutoff:
                break
            if trade.is_buy:
                buy_vol += trade.notional
            else:
                sell_vol += trade.notional

        total = buy_vol + sell_vol
        delta = buy_vol - sell_vol
        ratio = buy_vol / sell_vol if sell_vol > 0 else float('inf')

        return {
            "buy_volume": buy_vol,
            "sell_volume": sell_vol,
            "total_volume": total,
            "delta": delta,
            "ratio": ratio,
        }


class DataStore:
    """
    Central data store for all tracked symbols.
    Thread-safe for asyncio (single-threaded event loop).
    """

    def __init__(self):
        self.symbols: dict[str, SymbolData] = {}
        self.liquidations: deque[dict] = deque(maxlen=1000)
        self.funding_rates: dict[str, float] = {}
        self._start_time = time.time()

    def ensure_symbol(self, symbol: str) -> SymbolData:
        """Get or create data container for a symbol."""
        if symbol not in self.symbols:
            self.symbols[symbol] = SymbolData(symbol)
        return self.symbols[symbol]

    async def handle_depth(self, stream: str, data: dict):
        """Callback for depth stream."""
        symbol = data.get("s", stream.split("@")[0].upper())
        sym_data = self.ensure_symbol(symbol)
        sym_data.update_order_book(data)

    async def handle_trade(self, stream: str, data: dict):
        """Callback for @trade or @aggTrade stream."""
        symbol = data.get("s", stream.split("@")[0].upper())
        sym_data = self.ensure_symbol(symbol)
        sym_data.add_trade(data)

    async def handle_kline(self, stream: str, data: dict):
        """Callback for kline stream."""
        symbol = data.get("s", stream.split("@")[0].upper() if "s" not in data else data["s"])
        # The kline data may have the symbol at the top level or nested in 'k'
        if "k" in data:
            symbol = data.get("s", data["k"].get("s", symbol))
        sym_data = self.ensure_symbol(symbol)
        sym_data.update_kline(data)

    async def handle_force_order(self, stream: str, data: dict):
        """Callback for forceOrder (liquidation) stream."""
        order = data.get("o", data)
        liq = {
            "symbol": order.get("s", ""),
            "side": order.get("S", ""),  # BUY = short liquidated, SELL = long liquidated
            "price": float(order.get("p", 0)),
            "quantity": float(order.get("q", 0)),
            "notional": float(order.get("p", 0)) * float(order.get("q", 0)),
            "timestamp": time.time(),
        }
        self.liquidations.append(liq)
        logger.debug(f"Liquidation: {liq['symbol']} {liq['side']} ${liq['notional']:,.0f}")

    async def handle_ticker(self, stream: str, data: dict):
        """Callback for individual ticker updates."""
        # This is used for the all-ticker stream (!ticker@arr)
        if isinstance(data, list):
            for item in data:
                symbol = item.get("s", "")
                if symbol in self.symbols:
                    self.symbols[symbol].last_price = float(item.get("c", 0))
        else:
            symbol = data.get("s", "")
            if symbol in self.symbols:
                self.symbols[symbol].last_price = float(data.get("c", 0))

    def get_snapshot(self) -> dict:
        """
        Get a snapshot of all symbol data for display.
        Returns a dict of symbol -> summary metrics.
        """
        snapshot = {}
        for symbol, data in self.symbols.items():
            ob = data.order_book
            flow = data.get_trade_flow(window_seconds=60)
            vol_stats = data.get_volume_stats(window_seconds=3600)

            snapshot[symbol] = {
                "price": data.last_price,
                "bid": ob.best_bid,
                "ask": ob.best_ask,
                "spread_bps": round(ob.spread_bps, 2),
                "obi_10": round(ob.imbalance(10), 4),
                "obi_20": round(ob.imbalance(20), 4),
                "buy_vol_1m": round(flow["buy_volume"], 2),
                "sell_vol_1m": round(flow["sell_volume"], 2),
                "delta_1m": round(flow["delta"], 2),
                "vol_zscore": round(vol_stats["zscore"], 2),
                "trades_stored": len(data.recent_trades),
                "ob_age_ms": round((time.time() - ob.last_update) * 1000, 0) if ob.last_update else -1,
            }
        return snapshot

    def get_recent_liquidations(self, window_seconds: int = 300) -> list[dict]:
        """Get liquidations from the last N seconds."""
        cutoff = time.time() - window_seconds
        return [l for l in self.liquidations if l["timestamp"] >= cutoff]

    @property
    def uptime(self) -> float:
        return time.time() - self._start_time
