"""
Order Manager — handles order placement, cancellation, and tracking on Binance Futures.
Supports both testnet and live trading.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

import aiohttp

from config.settings import settings

logger = logging.getLogger(__name__)

try:
    from binance.client import Client as BinanceClient
    from binance.enums import *
    BINANCE_AVAILABLE = True
except ImportError:
    BINANCE_AVAILABLE = False
    logger.warning("python-binance not installed. Order execution disabled.")


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_MARKET = "STOP_MARKET"
    TAKE_PROFIT_MARKET = "TAKE_PROFIT_MARKET"


@dataclass
class OrderResult:
    """Result of an order placement."""
    success: bool
    order_id: str = ""
    symbol: str = ""
    side: str = ""
    order_type: str = ""
    quantity: float = 0.0
    price: float = 0.0
    status: str = ""
    error: str = ""
    timestamp: float = 0.0
    raw_response: dict = field(default_factory=dict)


class OrderManager:
    """
    Manages order execution on Binance Futures.
    
    All orders go through the risk manager first.
    Supports market orders with attached SL/TP.
    """

    def __init__(self):
        self._client = None
        self._orders: list[OrderResult] = []
        self._is_paper = True  # Default to paper trading

    def _ensure_client(self):
        """Initialize Binance client if not already done."""
        if self._client is not None:
            return

        if not BINANCE_AVAILABLE:
            raise RuntimeError("python-binance not installed")

        api_key = settings.binance.api_key
        api_secret = settings.binance.api_secret

        if not api_key or not api_secret:
            logger.warning("No Binance API keys configured. Running in paper-trade mode.")
            self._is_paper = True
            return

        self._client = BinanceClient(api_key, api_secret, testnet=settings.binance.testnet)
        self._is_paper = False
        logger.info(f"Binance client initialized (testnet={settings.binance.testnet})")

    async def set_leverage(self, symbol: str, leverage: int) -> bool:
        """Set leverage for a symbol."""
        if self._is_paper:
            logger.info(f"[PAPER] Set leverage {symbol} = {leverage}x")
            return True

        try:
            self._ensure_client()
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._client.futures_change_leverage(
                    symbol=symbol, leverage=leverage
                )
            )
            logger.info(f"Leverage set: {symbol} = {leverage}x")
            return True
        except Exception as e:
            logger.error(f"Failed to set leverage for {symbol}: {e}")
            return False

    async def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        reduce_only: bool = False,
    ) -> OrderResult:
        """Place a market order."""
        if self._is_paper:
            return self._paper_order(symbol, side, "MARKET", quantity)

        try:
            self._ensure_client()
            loop = asyncio.get_event_loop()

            params = {
                "symbol": symbol,
                "side": side,
                "type": "MARKET",
                "quantity": quantity,
            }
            if reduce_only:
                params["reduceOnly"] = "true"

            response = await loop.run_in_executor(
                None,
                lambda: self._client.futures_create_order(**params)
            )

            result = OrderResult(
                success=True,
                order_id=str(response.get("orderId", "")),
                symbol=symbol,
                side=side,
                order_type="MARKET",
                quantity=quantity,
                price=float(response.get("avgPrice", 0)),
                status=response.get("status", ""),
                timestamp=time.time(),
                raw_response=response,
            )
            self._orders.append(result)
            logger.info(f"Order placed: {side} {quantity} {symbol} @ market | ID={result.order_id}")
            return result

        except Exception as e:
            logger.error(f"Order failed: {side} {quantity} {symbol} — {e}")
            return OrderResult(success=False, symbol=symbol, side=side, error=str(e))

    async def place_stop_loss(
        self,
        symbol: str,
        side: str,
        quantity: float,
        stop_price: float,
    ) -> OrderResult:
        """Place a stop-loss market order."""
        # SL side is opposite of position: LONG position → SELL SL
        sl_side = "SELL" if side == "BUY" else "BUY"

        if self._is_paper:
            return self._paper_order(symbol, sl_side, "STOP_MARKET", quantity, stop_price)

        try:
            self._ensure_client()
            loop = asyncio.get_event_loop()

            response = await loop.run_in_executor(
                None,
                lambda: self._client.futures_create_order(
                    symbol=symbol,
                    side=sl_side,
                    type="STOP_MARKET",
                    quantity=quantity,
                    stopPrice=str(stop_price),
                    closePosition="true",
                )
            )

            result = OrderResult(
                success=True,
                order_id=str(response.get("orderId", "")),
                symbol=symbol,
                side=sl_side,
                order_type="STOP_MARKET",
                quantity=quantity,
                price=stop_price,
                status=response.get("status", ""),
                timestamp=time.time(),
                raw_response=response,
            )
            self._orders.append(result)
            logger.info(f"SL placed: {sl_side} {symbol} @ ${stop_price:,.2f} | ID={result.order_id}")
            return result

        except Exception as e:
            logger.error(f"SL order failed: {symbol} @ ${stop_price:,.2f} — {e}")
            return OrderResult(success=False, symbol=symbol, error=str(e))

    async def place_take_profit(
        self,
        symbol: str,
        side: str,
        quantity: float,
        tp_price: float,
    ) -> OrderResult:
        """Place a take-profit market order."""
        tp_side = "SELL" if side == "BUY" else "BUY"

        if self._is_paper:
            return self._paper_order(symbol, tp_side, "TAKE_PROFIT_MARKET", quantity, tp_price)

        try:
            self._ensure_client()
            loop = asyncio.get_event_loop()

            response = await loop.run_in_executor(
                None,
                lambda: self._client.futures_create_order(
                    symbol=symbol,
                    side=tp_side,
                    type="TAKE_PROFIT_MARKET",
                    quantity=quantity,
                    stopPrice=str(tp_price),
                    closePosition="true",
                )
            )

            result = OrderResult(
                success=True,
                order_id=str(response.get("orderId", "")),
                symbol=symbol,
                side=tp_side,
                order_type="TAKE_PROFIT_MARKET",
                quantity=quantity,
                price=tp_price,
                status=response.get("status", ""),
                timestamp=time.time(),
                raw_response=response,
            )
            self._orders.append(result)
            logger.info(f"TP placed: {tp_side} {symbol} @ ${tp_price:,.2f} | ID={result.order_id}")
            return result

        except Exception as e:
            logger.error(f"TP order failed: {symbol} @ ${tp_price:,.2f} — {e}")
            return OrderResult(success=False, symbol=symbol, error=str(e))

    async def get_account_balance(self) -> float:
        """Get the current USDT futures balance."""
        if self._is_paper:
            return 240.0  # Default paper balance

        try:
            self._ensure_client()
            loop = asyncio.get_event_loop()
            account = await loop.run_in_executor(
                None, self._client.futures_account
            )
            for asset in account.get("assets", []):
                if asset["asset"] == "USDT":
                    return float(asset.get("walletBalance", 0))
            return 0.0
        except Exception as e:
            logger.error(f"Failed to get balance: {e}")
            return 0.0

    async def get_open_positions(self) -> list[dict]:
        """Get all open futures positions."""
        if self._is_paper:
            return []

        try:
            self._ensure_client()
            loop = asyncio.get_event_loop()
            positions = await loop.run_in_executor(
                None, self._client.futures_position_information
            )
            open_positions = []
            for p in positions:
                qty = float(p.get("positionAmt", 0))
                if qty != 0:
                    open_positions.append({
                        "symbol": p["symbol"],
                        "side": "LONG" if qty > 0 else "SHORT",
                        "quantity": abs(qty),
                        "entry_price": float(p.get("entryPrice", 0)),
                        "mark_price": float(p.get("markPrice", 0)),
                        "unrealized_pnl": float(p.get("unRealizedProfit", 0)),
                        "leverage": int(p.get("leverage", 1)),
                    })
            return open_positions
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            return []

    def _paper_order(
        self, symbol: str, side: str, order_type: str,
        quantity: float, price: float = 0.0
    ) -> OrderResult:
        """Simulate a paper trade order."""
        result = OrderResult(
            success=True,
            order_id=f"PAPER-{int(time.time() * 1000)}",
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            status="PAPER",
            timestamp=time.time(),
        )
        self._orders.append(result)
        logger.info(f"[PAPER] {side} {quantity} {symbol} @ ${price:,.2f} ({order_type})")
        return result

    @property
    def order_history(self) -> list[OrderResult]:
        return self._orders

    @property
    def is_paper_trading(self) -> bool:
        return self._is_paper
