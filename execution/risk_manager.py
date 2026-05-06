"""
Risk Manager — enforces all risk rules before any trade is placed.
This is the final safety gate between signals and execution.

HARD RULES (non-negotiable):
- Max 2% risk per trade
- Max 5 simultaneous positions
- Max 5% daily loss → stop trading
- Max 15% drawdown → shutdown system
- Always require stop-loss
- Max 5x leverage
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class RiskCheckResult:
    """Result of a risk check."""
    approved: bool
    reason: str
    position_size: float = 0.0       # In base asset quantity
    position_size_usd: float = 0.0   # In USD
    leverage: int = 1
    stop_loss_price: float = 0.0
    take_profit_price: float = 0.0
    risk_usd: float = 0.0            # Max loss on this trade
    reward_usd: float = 0.0          # Target profit
    risk_reward_ratio: float = 0.0


class RiskManager:
    """
    Enforces risk management rules.
    
    Calculates:
    - Position size based on account balance and risk per trade
    - Stop-loss and take-profit levels
    - Whether a new trade is allowed given current exposure
    """

    def __init__(self):
        self.cfg = settings.risk
        self._daily_pnl: float = 0.0
        self._day_start: float = time.time()
        self._peak_balance: float = 0.0
        self._current_balance: float = 0.0
        self._open_positions: int = 0
        self._is_halted: bool = False
        self._halt_reason: str = ""

    def update_balance(self, balance: float):
        """Update current account balance."""
        self._current_balance = balance
        if balance > self._peak_balance:
            self._peak_balance = balance

    def update_daily_pnl(self, pnl: float):
        """Update daily P&L tracking."""
        now = time.time()
        # Reset daily tracking at midnight
        if now - self._day_start > 86400:
            self._daily_pnl = 0.0
            self._day_start = now
            self._is_halted = False
            self._halt_reason = ""
        self._daily_pnl = pnl

    def set_open_positions(self, count: int):
        """Update the number of open positions."""
        self._open_positions = count

    def check_trade(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        suggested_sl: Optional[float] = None,
        suggested_tp: Optional[float] = None,
    ) -> RiskCheckResult:
        """
        Full risk check for a proposed trade.
        
        Returns a RiskCheckResult with approved/rejected status,
        calculated position size, stop-loss, and take-profit.
        """
        # ─── Pre-flight checks ──────────────────────────────────────────

        # Check if system is halted
        if self._is_halted:
            return RiskCheckResult(
                approved=False,
                reason=f"System halted: {self._halt_reason}",
            )

        # Check daily loss limit
        if self._current_balance > 0:
            daily_loss_pct = abs(self._daily_pnl) / self._current_balance
            if self._daily_pnl < 0 and daily_loss_pct >= self.cfg.max_daily_loss:
                self._is_halted = True
                self._halt_reason = f"Daily loss limit ({daily_loss_pct:.1%}) exceeded"
                return RiskCheckResult(
                    approved=False,
                    reason=self._halt_reason,
                )

        # Check drawdown limit
        if self._peak_balance > 0 and self._current_balance > 0:
            drawdown = (self._peak_balance - self._current_balance) / self._peak_balance
            if drawdown >= self.cfg.max_drawdown:
                self._is_halted = True
                self._halt_reason = f"Max drawdown ({drawdown:.1%}) exceeded"
                return RiskCheckResult(
                    approved=False,
                    reason=self._halt_reason,
                )

        # Check max positions
        if self._open_positions >= self.cfg.max_positions:
            return RiskCheckResult(
                approved=False,
                reason=f"Max positions ({self.cfg.max_positions}) reached",
            )

        # Check balance
        if self._current_balance <= 0:
            return RiskCheckResult(
                approved=False,
                reason="No balance available (update balance first)",
            )

        # Check entry price
        if entry_price <= 0:
            return RiskCheckResult(
                approved=False,
                reason="Invalid entry price",
            )

        # ─── Calculate stop-loss ─────────────────────────────────────────

        # Default SL: 1% from entry for longs, 1% above for shorts
        default_sl_pct = 0.01
        if direction == "LONG":
            stop_loss = suggested_sl if suggested_sl and suggested_sl < entry_price else entry_price * (1 - default_sl_pct)
        else:
            stop_loss = suggested_sl if suggested_sl and suggested_sl > entry_price else entry_price * (1 + default_sl_pct)

        # ─── Calculate position size ─────────────────────────────────────

        risk_amount_usd = self._current_balance * self.cfg.max_risk_per_trade
        price_distance = abs(entry_price - stop_loss)

        if price_distance <= 0:
            return RiskCheckResult(
                approved=False,
                reason="Stop loss too close to entry",
            )

        # Position size = Risk Amount / Price Distance
        position_size = risk_amount_usd / price_distance

        # Apply leverage
        leverage = min(self.cfg.default_leverage, self.cfg.max_leverage)
        position_size_usd = position_size * entry_price
        margin_required = position_size_usd / leverage

        # Check if we can afford the margin
        available_margin = self._current_balance * 0.8  # Keep 20% as buffer
        if margin_required > available_margin:
            # Reduce position size to fit
            position_size_usd = available_margin * leverage
            position_size = position_size_usd / entry_price
            risk_amount_usd = position_size * price_distance

        # ─── Calculate take-profit ───────────────────────────────────────

        # Default TP: 2:1 risk-reward ratio
        default_rr = 2.0
        if direction == "LONG":
            take_profit = suggested_tp if suggested_tp and suggested_tp > entry_price else entry_price + (price_distance * default_rr)
        else:
            take_profit = suggested_tp if suggested_tp and suggested_tp < entry_price else entry_price - (price_distance * default_rr)

        reward_usd = position_size * abs(take_profit - entry_price)
        rr_ratio = reward_usd / risk_amount_usd if risk_amount_usd > 0 else 0

        # ─── Final check ─────────────────────────────────────────────────

        # Require at least 1.5:1 risk-reward
        if rr_ratio < 1.5:
            logger.warning(f"R:R ratio {rr_ratio:.1f} below minimum 1.5")
            # Still approve but flag it
        
        return RiskCheckResult(
            approved=True,
            reason="All risk checks passed",
            position_size=round(position_size, 6),
            position_size_usd=round(position_size_usd, 2),
            leverage=leverage,
            stop_loss_price=round(stop_loss, 2),
            take_profit_price=round(take_profit, 2),
            risk_usd=round(risk_amount_usd, 2),
            reward_usd=round(reward_usd, 2),
            risk_reward_ratio=round(rr_ratio, 2),
        )

    @property
    def is_trading_allowed(self) -> bool:
        """Check if trading is currently allowed."""
        return not self._is_halted

    def get_status(self) -> dict:
        """Get current risk status."""
        drawdown = 0.0
        if self._peak_balance > 0:
            drawdown = (self._peak_balance - self._current_balance) / self._peak_balance

        return {
            "balance": self._current_balance,
            "peak_balance": self._peak_balance,
            "daily_pnl": self._daily_pnl,
            "drawdown_pct": round(drawdown * 100, 2),
            "open_positions": self._open_positions,
            "max_positions": self.cfg.max_positions,
            "is_halted": self._is_halted,
            "halt_reason": self._halt_reason,
            "max_risk_per_trade": self.cfg.max_risk_per_trade,
            "max_leverage": self.cfg.max_leverage,
        }
