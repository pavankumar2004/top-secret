"""
Pair Screener — dynamically selects the top N trading pairs by 24h volume.
Refreshes periodically to always trade the most liquid pairs.
"""

import asyncio
import logging
import time
from typing import Optional

import aiohttp

from config.settings import settings

logger = logging.getLogger(__name__)


class PairScreener:
    """
    Screens and ranks Binance Futures pairs by 24h quote volume.
    Returns the top N most active USDT-margined perpetual contracts.
    """

    def __init__(self):
        self.cfg = settings.screener
        self.top_pairs: list[dict] = []
        self._last_refresh: float = 0
        self._session: Optional[aiohttp.ClientSession] = None

    async def _ensure_session(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def fetch_all_tickers(self) -> list[dict]:
        """Fetch 24h ticker stats for all futures symbols."""
        await self._ensure_session()
        url = f"{settings.binance.rest_base}/fapi/v1/ticker/24hr"

        try:
            async with self._session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    logger.error(f"Failed to fetch tickers: HTTP {resp.status}")
                    return []
                data = await resp.json()
                return data
        except Exception as e:
            logger.error(f"Error fetching tickers: {e}")
            return []

    async def fetch_exchange_info(self) -> dict:
        """Fetch exchange info to filter for perpetual contracts only."""
        await self._ensure_session()
        url = f"{settings.binance.rest_base}/fapi/v1/exchangeInfo"

        try:
            async with self._session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    logger.error(f"Failed to fetch exchange info: HTTP {resp.status}")
                    return {}
                return await resp.json()
        except Exception as e:
            logger.error(f"Error fetching exchange info: {e}")
            return {}

    def _filter_and_rank(self, tickers: list[dict], perpetual_symbols: set[str]) -> list[dict]:
        """Filter by criteria and rank by quote volume."""
        filtered = []

        for t in tickers:
            symbol = t.get("symbol", "")

            # Must be a perpetual contract
            if symbol not in perpetual_symbols:
                continue

            # Must end with our quote asset
            if not symbol.endswith(self.cfg.quote_asset):
                continue

            # Must not be blacklisted
            if symbol in self.cfg.blacklist:
                continue

            quote_volume = float(t.get("quoteVolume", 0))

            # Must meet minimum volume
            if quote_volume < self.cfg.min_volume_usdt:
                continue

            filtered.append({
                "symbol": symbol,
                "price": float(t.get("lastPrice", 0)),
                "price_change_pct": float(t.get("priceChangePercent", 0)),
                "volume_usdt": quote_volume,
                "trade_count": int(t.get("count", 0)),
                "high_24h": float(t.get("highPrice", 0)),
                "low_24h": float(t.get("lowPrice", 0)),
                "weighted_avg_price": float(t.get("weightedAvgPrice", 0)),
            })

        # Sort by volume descending
        filtered.sort(key=lambda x: x["volume_usdt"], reverse=True)

        return filtered[:self.cfg.top_n]

    async def refresh(self) -> list[dict]:
        """
        Refresh the top pairs list.
        Returns the new top N pairs sorted by 24h volume.
        """
        logger.info("Refreshing pair rankings...")

        # Get perpetual symbols
        exchange_info = await self.fetch_exchange_info()
        perpetual_symbols = set()
        if exchange_info:
            for s in exchange_info.get("symbols", []):
                if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING":
                    perpetual_symbols.add(s["symbol"])

        # Get current tickers
        tickers = await self.fetch_all_tickers()
        if not tickers:
            logger.warning("No ticker data received, keeping previous pairs")
            return self.top_pairs

        # Filter and rank
        self.top_pairs = self._filter_and_rank(tickers, perpetual_symbols)
        self._last_refresh = time.time()

        symbols = [p["symbol"] for p in self.top_pairs]
        logger.info(f"Top {len(symbols)} pairs: {symbols}")

        return self.top_pairs

    async def get_top_pairs(self) -> list[dict]:
        """
        Get current top pairs, refreshing if stale.
        """
        now = time.time()
        if not self.top_pairs or (now - self._last_refresh) > self.cfg.refresh_interval:
            await self.refresh()
        return self.top_pairs

    @property
    def symbols(self) -> list[str]:
        """Get just the symbol names of current top pairs."""
        return [p["symbol"] for p in self.top_pairs]
