"""
Quick test script — verifies real-time data flow for 15 seconds.
Uses live Binance (public, no API key needed for market data).
"""

import asyncio
import logging
import sys
import time

sys.path.insert(0, ".")

from data.pair_screener import PairScreener
from data.websocket_manager import WebSocketManager
from data.data_store import DataStore
from config.settings import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("test")

# Override to use live endpoints (public data, no key needed)
settings.binance.testnet = False


async def main():
    screener = PairScreener()
    ws = WebSocketManager()
    store = DataStore()

    # Screen pairs
    pairs = await screener.get_top_pairs()
    symbols = [p["symbol"] for p in pairs[:5]]  # Top 5 for test
    logger.info(f"Testing with: {symbols}")

    # Initialize store
    for s in symbols:
        store.ensure_symbol(s)

    # Register callbacks — use @trade (not @aggTrade, blocked in India)
    ws.on("depth20@100ms", store.handle_depth)
    ws.on("depth20", store.handle_depth)
    ws.on("trade", store.handle_trade)

    # Connect with working streams only
    await ws.subscribe_symbols(symbols, ["depth20@100ms", "trade"])

    logger.info("Collecting data for 15 seconds...")
    await asyncio.sleep(15)

    # Print results
    snapshot = store.get_snapshot()
    print("\n" + "=" * 110)
    print(f"{'Symbol':<12} {'Price':>12} {'Spread':>8} {'OBI-10':>10} {'OBI-20':>10} {'BuyVol':>12} {'SellVol':>12} {'Delta':>12} {'Trades':>8}")
    print("=" * 110)

    for symbol, m in snapshot.items():
        print(
            f"{symbol:<12} "
            f"${m['price']:>10,.2f} "
            f"{m['spread_bps']:>6.1f}bp "
            f"{m['obi_10']:>+10.4f} "
            f"{m['obi_20']:>+10.4f} "
            f"${m['buy_vol_1m']:>10,.0f} "
            f"${m['sell_vol_1m']:>10,.0f} "
            f"${m['delta_1m']:>10,.0f} "
            f"{m['trades_stored']:>8}"
        )

    print("=" * 110)

    # Connection stats
    stats = ws.get_stats()
    total_msgs = sum(s["messages"] for s in stats.values())
    logger.info(f"Total WS messages: {total_msgs}")

    await ws.unsubscribe_all()
    await screener.close()


asyncio.run(main())
