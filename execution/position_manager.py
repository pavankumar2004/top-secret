"""
Position Manager — tracks open positions and their P&L in real-time.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from data.data_store import DataStore

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """A tracked trading position."""
    symbol: str
    direction: str           # "LONG" or "SHORT"
    entry_price: float
    quantity: float
    entry_time: float
    leverage: int = 1
    stop_loss: float = 0.0
    take_profit: float = 0.0
    order_id: str = ""

    # Tracking
    peak_pnl: float = 0.0
    trough_pnl: float = 0.0
    current_pnl: float = 0.0
    closed: bool = False
    close_price: float = 0.0
    close_time: float = 0.0
    close_reason: str = ""    # "TP", "SL", "MANUAL", "SIGNAL"

    @property
    def position_value(self) -> float:
        return self.entry_price * self.quantity

    @property
    def margin_used(self) -> float:
        return self.position_value / self.leverage

    @property
    def duration_seconds(self) -> float:
        end = self.close_time if self.closed else time.time()
        return end - self.entry_time

    @property
    def duration_str(self) -> str:
        secs = self.duration_seconds
        if secs < 60:
            return f"{secs:.0f}s"
        elif secs < 3600:
            return f"{secs / 60:.1f}m"
        else:
            return f"{secs / 3600:.1f}h"

    def update_pnl(self, current_price: float):
        """Update P&L based on current market price."""
        if self.closed:
            return

        if self.direction == "LONG":
            self.current_pnl = (current_price - self.entry_price) * self.quantity
        else:
            self.current_pnl = (self.entry_price - current_price) * self.quantity

        self.peak_pnl = max(self.peak_pnl, self.current_pnl)
        self.trough_pnl = min(self.trough_pnl, self.current_pnl)

    def should_stop_loss(self, current_price: float) -> bool:
        """Check if stop-loss should trigger."""
        if self.stop_loss <= 0:
            return False
        if self.direction == "LONG":
            return current_price <= self.stop_loss
        else:
            return current_price >= self.stop_loss

    def should_take_profit(self, current_price: float) -> bool:
        """Check if take-profit should trigger."""
        if self.take_profit <= 0:
            return False
        if self.direction == "LONG":
            return current_price >= self.take_profit
        else:
            return current_price <= self.take_profit

    def close(self, price: float, reason: str):
        """Close the position."""
        self.closed = True
        self.close_price = price
        self.close_time = time.time()
        self.close_reason = reason
        self.update_pnl(price)


class PositionManager:
    """
    Manages all open and closed positions.
    Updates P&L from live market data.
    """

    def __init__(self, data_store: DataStore):
        self.store = data_store
        self.open_positions: dict[str, Position] = {}  # symbol -> Position
        self.closed_positions: list[Position] = []
        self.total_realized_pnl: float = 0.0
        self._trade_count = 0

    def open_position(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        quantity: float,
        leverage: int = 1,
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
        order_id: str = "",
    ) -> Position:
        """Open a new position."""
        if symbol in self.open_positions:
            logger.warning(f"Position already open for {symbol}, closing first")
            self.close_position(symbol, entry_price, "REPLACED")

        position = Position(
            symbol=symbol,
            direction=direction,
            entry_price=entry_price,
            quantity=quantity,
            entry_time=time.time(),
            leverage=leverage,
            stop_loss=stop_loss,
            take_profit=take_profit,
            order_id=order_id,
        )

        self.open_positions[symbol] = position
        self._trade_count += 1

        logger.info(
            f"📈 POSITION OPENED: {direction} {quantity} {symbol} "
            f"@ ${entry_price:,.2f} | SL=${stop_loss:,.2f} TP=${take_profit:,.2f} "
            f"| {leverage}x leverage"
        )

        return position

    def close_position(self, symbol: str, price: float, reason: str) -> Optional[Position]:
        """Close an open position."""
        if symbol not in self.open_positions:
            logger.warning(f"No open position for {symbol}")
            return None

        position = self.open_positions.pop(symbol)
        position.close(price, reason)
        self.closed_positions.append(position)
        self.total_realized_pnl += position.current_pnl

        emoji = "✅" if position.current_pnl >= 0 else "❌"
        logger.info(
            f"{emoji} POSITION CLOSED: {position.direction} {symbol} "
            f"@ ${price:,.2f} | PnL=${position.current_pnl:+,.2f} "
            f"| Reason={reason} | Duration={position.duration_str}"
        )

        return position

    def update_all(self):
        """Update P&L for all open positions from live data."""
        for symbol, pos in list(self.open_positions.items()):
            sym_data = self.store.symbols.get(symbol)
            if not sym_data or sym_data.last_price <= 0:
                continue

            current_price = sym_data.last_price
            pos.update_pnl(current_price)

            # Check SL/TP triggers
            if pos.should_stop_loss(current_price):
                logger.warning(f"🛑 STOP LOSS triggered for {symbol} @ ${current_price:,.2f}")
                self.close_position(symbol, current_price, "SL")

            elif pos.should_take_profit(current_price):
                logger.info(f"🎯 TAKE PROFIT triggered for {symbol} @ ${current_price:,.2f}")
                self.close_position(symbol, current_price, "TP")

    @property
    def total_unrealized_pnl(self) -> float:
        return sum(p.current_pnl for p in self.open_positions.values())

    @property
    def total_pnl(self) -> float:
        return self.total_realized_pnl + self.total_unrealized_pnl

    @property
    def win_rate(self) -> float:
        if not self.closed_positions:
            return 0.0
        wins = sum(1 for p in self.closed_positions if p.current_pnl > 0)
        return wins / len(self.closed_positions)

    def get_summary(self) -> dict:
        """Get position manager summary."""
        return {
            "open_positions": len(self.open_positions),
            "total_trades": self._trade_count,
            "closed_trades": len(self.closed_positions),
            "win_rate": f"{self.win_rate:.0%}" if self.closed_positions else "N/A",
            "realized_pnl": round(self.total_realized_pnl, 2),
            "unrealized_pnl": round(self.total_unrealized_pnl, 2),
            "total_pnl": round(self.total_pnl, 2),
            "positions": {
                sym: {
                    "direction": p.direction,
                    "entry": p.entry_price,
                    "current_pnl": round(p.current_pnl, 2),
                    "duration": p.duration_str,
                    "sl": p.stop_loss,
                    "tp": p.take_profit,
                }
                for sym, p in self.open_positions.items()
            },
        }
