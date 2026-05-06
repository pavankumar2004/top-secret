"""
Trade Executor — the final pipeline stage that turns AI-approved signals into trades.

Pipeline: Signal Aggregator → AI Filter → Risk Manager → Trade Executor → Position Manager
"""

import asyncio
import logging
import time
from typing import Optional

from data.data_store import DataStore
from signals.aggregator import TradeCandidate
from ai.analyzer import AIVerdict
from execution.risk_manager import RiskManager, RiskCheckResult
from execution.order_manager import OrderManager, OrderResult
from execution.position_manager import PositionManager, Position

logger = logging.getLogger(__name__)


class TradeExecutor:
    """
    Executes trades that have passed all checks.
    
    Flow:
    1. Receive AI-approved candidate
    2. Run risk manager checks
    3. Calculate position size
    4. Place market order + SL + TP
    5. Track position
    """

    def __init__(self, data_store: DataStore):
        self.store = data_store
        self.risk_manager = RiskManager()
        self.order_manager = OrderManager()
        self.position_manager = PositionManager(data_store)
        self._execution_count = 0
        self._rejected_count = 0

    async def initialize(self):
        """Initialize the executor with current account state."""
        balance = await self.order_manager.get_account_balance()
        self.risk_manager.update_balance(balance)
        logger.info(
            f"Trade executor initialized | "
            f"Balance: ${balance:,.2f} | "
            f"Paper: {self.order_manager.is_paper_trading}"
        )

    async def execute(
        self,
        candidate: TradeCandidate,
        verdict: AIVerdict,
    ) -> Optional[Position]:
        """
        Execute a trade for an AI-approved candidate.
        
        Returns the opened Position if successful, None otherwise.
        """
        symbol = candidate.symbol
        direction = candidate.direction
        price = candidate.price

        if price <= 0:
            # Get price from data store
            sym_data = self.store.symbols.get(symbol)
            if sym_data:
                price = sym_data.last_price
            if price <= 0:
                logger.error(f"Cannot execute: no price for {symbol}")
                return None

        logger.info(
            f"Executing: {direction} {symbol} @ ${price:,.2f} "
            f"(Score={candidate.composite_score}, AI={verdict.verdict})"
        )

        # ─── Step 1: Risk check ──────────────────────────────────────────

        # Refresh balance
        balance = await self.order_manager.get_account_balance()
        self.risk_manager.update_balance(balance)
        
        positions = await self.order_manager.get_open_positions()
        self.risk_manager.set_open_positions(len(positions) + len(self.position_manager.open_positions))

        risk_check = self.risk_manager.check_trade(
            symbol=symbol,
            direction=direction,
            entry_price=price,
            suggested_sl=verdict.suggested_sl,
            suggested_tp=verdict.suggested_tp,
        )

        if not risk_check.approved:
            logger.warning(f"Risk check FAILED for {symbol}: {risk_check.reason}")
            self._rejected_count += 1
            return None

        logger.info(
            f"Risk check passed: "
            f"Size={risk_check.position_size:.6f} ({risk_check.position_size_usd:,.2f} USD) | "
            f"Leverage={risk_check.leverage}x | "
            f"SL=${risk_check.stop_loss_price:,.2f} | "
            f"TP=${risk_check.take_profit_price:,.2f} | "
            f"Risk=${risk_check.risk_usd:,.2f} | "
            f"R:R={risk_check.risk_reward_ratio:.1f}"
        )

        # ─── Step 2: Set leverage ────────────────────────────────────────

        await self.order_manager.set_leverage(symbol, risk_check.leverage)

        # ─── Step 3: Place market order ──────────────────────────────────

        side = "BUY" if direction == "LONG" else "SELL"
        order = await self.order_manager.place_market_order(
            symbol=symbol,
            side=side,
            quantity=risk_check.position_size,
        )

        if not order.success:
            logger.error(f"Market order FAILED: {order.error}")
            return None

        # ─── Step 4: Place SL and TP ─────────────────────────────────────

        sl_result = await self.order_manager.place_stop_loss(
            symbol=symbol,
            side=side,
            quantity=risk_check.position_size,
            stop_price=risk_check.stop_loss_price,
        )

        tp_result = await self.order_manager.place_take_profit(
            symbol=symbol,
            side=side,
            quantity=risk_check.position_size,
            tp_price=risk_check.take_profit_price,
        )

        # ─── Step 5: Track position ──────────────────────────────────────

        entry_price = order.price if order.price > 0 else price
        position = self.position_manager.open_position(
            symbol=symbol,
            direction=direction,
            entry_price=entry_price,
            quantity=risk_check.position_size,
            leverage=risk_check.leverage,
            stop_loss=risk_check.stop_loss_price,
            take_profit=risk_check.take_profit_price,
            order_id=order.order_id,
        )

        self._execution_count += 1

        logger.warning(
            f"🚀 TRADE EXECUTED: {direction} {risk_check.position_size:.6f} {symbol} "
            f"@ ${entry_price:,.2f} | "
            f"SL=${risk_check.stop_loss_price:,.2f} "
            f"TP=${risk_check.take_profit_price:,.2f} | "
            f"Risk=${risk_check.risk_usd:,.2f} R:R={risk_check.risk_reward_ratio:.1f}"
        )

        return position

    def update_positions(self):
        """Update all position P&Ls and check SL/TP triggers."""
        self.position_manager.update_all()

    def get_summary(self) -> dict:
        """Get executor summary."""
        pos_summary = self.position_manager.get_summary()
        risk_status = self.risk_manager.get_status()

        return {
            "executions": self._execution_count,
            "rejected": self._rejected_count,
            "paper_mode": self.order_manager.is_paper_trading,
            **pos_summary,
            "risk": risk_status,
        }
