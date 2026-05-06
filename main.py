"""
Trader — Real-time Binance trading system with AI analysis.

Main entry point. Starts the data pipeline:
1. Screens top pairs by volume
2. Opens WebSocket streams for all tracked pairs
3. Stores and processes data in real-time
4. Displays live dashboard

Usage:
    python main.py              # Run with live dashboard
    python main.py --headless   # Run without dashboard (logging only)
"""

import asyncio
import argparse
import logging
import signal
import sys

from config.settings import settings
from data.pair_screener import PairScreener
from data.websocket_manager import WebSocketManager
from data.data_store import DataStore
from signals.aggregator import SignalAggregator
from ai.analyzer import AIAnalyzer
from execution.trade_executor import TradeExecutor
from dashboard.terminal import run_dashboard


# ─── Logging ────────────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO", headless: bool = False):
    """Configure logging."""
    fmt = "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s"
    datefmt = "%H:%M:%S"

    handlers = []
    if headless:
        handlers.append(logging.StreamHandler(sys.stdout))

    # Always log to file
    import os
    os.makedirs(settings.log_dir, exist_ok=True)
    handlers.append(logging.FileHandler(f"{settings.log_dir}/trader.log"))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
    )

    # Suppress noisy libraries
    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)


logger = logging.getLogger("main")


# ─── Main System ────────────────────────────────────────────────────────────────

class TradingSystem:
    """Orchestrates the entire trading pipeline."""

    def __init__(self):
        self.screener = PairScreener()
        self.ws_manager = WebSocketManager()
        self.data_store = DataStore()
        self.signal_aggregator = SignalAggregator(self.data_store)
        self.ai_analyzer = AIAnalyzer(self.data_store)
        self.executor = TradeExecutor(self.data_store)
        self._shutdown_event = asyncio.Event()

    async def start(self, headless: bool = False):
        """Start the trading system."""
        logger.info("=" * 60)
        logger.info("  ⚡ TRADER — Real-Time Binance Trading System")
        logger.info("=" * 60)
        logger.info(f"  Mode: {'Headless' if headless else 'Dashboard'}")
        logger.info(f"  Testnet: {settings.binance.testnet}")
        logger.info(f"  AI: {'Enabled' if self.ai_analyzer.is_available else 'Disabled (no API key)'}")
        logger.info(f"  WS Endpoint: {settings.binance.ws_base}")
        logger.info(f"  REST Endpoint: {settings.binance.rest_base}")
        logger.info("=" * 60)

        try:
            # Step 1: Screen top pairs
            logger.info("Step 1/3: Screening top pairs by volume...")
            top_pairs = await self.screener.get_top_pairs()

            if not top_pairs:
                logger.error("No pairs found! Check your internet connection or API endpoint.")
                return

            symbols = [p["symbol"] for p in top_pairs]
            logger.info(f"Top {len(symbols)} pairs:")
            for i, p in enumerate(top_pairs, 1):
                logger.info(f"  {i:2d}. {p['symbol']:12s} | ${p['volume_usdt']:>15,.0f} vol | ${p['price']:>12,.2f} | {p['price_change_pct']:+.1f}%")

            # Ensure symbols exist in data store
            for sym in symbols:
                self.data_store.ensure_symbol(sym)

            # Step 2: Register WebSocket callbacks
            logger.info("Step 2/3: Registering stream callbacks...")
            self.ws_manager.on("depth20@100ms", self.data_store.handle_depth)
            self.ws_manager.on("depth20", self.data_store.handle_depth)
            self.ws_manager.on("trade", self.data_store.handle_trade)
            self.ws_manager.on("aggTrade", self.data_store.handle_trade)  # fallback
            self.ws_manager.on("forceOrder", self.data_store.handle_force_order)

            # Step 3: Open WebSocket streams
            logger.info("Step 3/3: Opening WebSocket streams...")

            # Subscribe to per-symbol streams
            # Note: Using @trade instead of @aggTrade (aggTrade is blocked in some regions)
            # Note: @kline_1m is blocked in some regions, we build candles from trades
            stream_types = [
                "depth20@100ms",   # Order book (top 20 levels, 100ms updates)
                "trade",           # Individual trades (works in all regions)
            ]
            await self.ws_manager.subscribe_symbols(symbols, stream_types)

            # Subscribe to global liquidation stream
            await self.ws_manager.subscribe_global("!forceOrder@arr")

            logger.info("All streams connected! System is live.")

            # Initialize trade executor
            await self.executor.initialize()

            # Step 4: Run main loop
            tasks = []

            if not headless:
                # Run dashboard
                tasks.append(asyncio.create_task(run_dashboard(self.data_store)))

            # Signal scanning loop (runs every 5 seconds)
            tasks.append(asyncio.create_task(self._signal_scan_loop()))

            # Position monitoring loop (updates P&L, checks SL/TP)
            tasks.append(asyncio.create_task(self._position_monitor_loop()))

            # Periodic pair refresh
            tasks.append(asyncio.create_task(self._pair_refresh_loop(symbols, stream_types)))

            # Periodic stats logging (for headless mode)
            if headless:
                tasks.append(asyncio.create_task(self._stats_log_loop()))

            # Wait for shutdown
            tasks.append(asyncio.create_task(self._shutdown_event.wait()))

            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

            # Cancel remaining tasks
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        except Exception as e:
            logger.error(f"System error: {e}", exc_info=True)
        finally:
            await self.shutdown()

    async def _signal_scan_loop(self):
        """Periodically scan for trading signals and run AI analysis."""
        # Wait for initial data to accumulate
        await asyncio.sleep(10)
        logger.info("Signal scanner started (scanning every 5s)")

        while not self._shutdown_event.is_set():
            try:
                # Run signal aggregator
                candidates = self.signal_aggregator.scan()

                # Log all scored candidates
                if candidates:
                    logger.info(f"--- Signal Scan: {len(candidates)} candidates ---")
                    for c in candidates[:5]:  # Top 5
                        logger.info(
                            f"  {c.symbol:12s} | {c.direction:6s} | "
                            f"Score={c.composite_score:5.1f} | {c.confidence} | "
                            f"Reasons: {', '.join(c.reasons[:3])}"
                        )

                # Get actionable candidates (score >= 40, confidence >= MEDIUM)
                actionable = [c for c in candidates if c.is_actionable]

                if actionable:
                    logger.warning(
                        f"🎯 {len(actionable)} ACTIONABLE signal(s) detected!"
                    )

                    # Send through AI filter (if available)
                    for candidate in actionable[:3]:  # Max 3 AI calls per scan
                        # Skip if we already have a position in this symbol
                        if candidate.symbol in self.executor.position_manager.open_positions:
                            continue

                        verdict = await self.ai_analyzer.filter_candidate(candidate)
                        if verdict.is_approved:
                            logger.warning(
                                f"✅ AI APPROVED: {candidate.symbol} {candidate.direction} "
                                f"Score={candidate.composite_score} | "
                                f"{verdict.reasoning}"
                            )
                            # Execute the trade!
                            position = await self.executor.execute(candidate, verdict)
                            if position:
                                logger.warning(
                                    f"🚀 Trade live: {position.direction} {position.symbol} "
                                    f"@ ${position.entry_price:,.2f}"
                                )
                        else:
                            logger.info(
                                f"❌ AI {verdict.verdict}: {candidate.symbol} | "
                                f"{verdict.reasoning}"
                            )

            except Exception as e:
                logger.error(f"Signal scan error: {e}", exc_info=True)

            await asyncio.sleep(5)

    async def _position_monitor_loop(self):
        """Monitor open positions: update P&L, check SL/TP every second."""
        await asyncio.sleep(15)  # Wait for data to accumulate
        logger.info("Position monitor started")

        while not self._shutdown_event.is_set():
            try:
                self.executor.update_positions()

                # Log position status every 30 seconds
                if self.executor.position_manager.open_positions:
                    summary = self.executor.get_summary()
                    if summary["open_positions"] > 0:
                        logger.info(
                            f"📊 Positions: {summary['open_positions']} open | "
                            f"Unrealized PnL: ${summary['unrealized_pnl']:+,.2f} | "
                            f"Realized PnL: ${summary['realized_pnl']:+,.2f} | "
                            f"Win Rate: {summary['win_rate']}"
                        )
            except Exception as e:
                logger.error(f"Position monitor error: {e}")

            await asyncio.sleep(1)

    async def _pair_refresh_loop(self, current_symbols: list[str], stream_types: list[str]):
        """Periodically refresh pair rankings and resubscribe if changed."""
        while not self._shutdown_event.is_set():
            await asyncio.sleep(settings.screener.refresh_interval)
            try:
                new_pairs = await self.screener.refresh()
                new_symbols = [p["symbol"] for p in new_pairs]

                if set(new_symbols) != set(current_symbols):
                    logger.info(f"Pair rankings changed! Resubscribing...")
                    logger.info(f"  Old: {current_symbols}")
                    logger.info(f"  New: {new_symbols}")

                    # Ensure new symbols exist in store
                    for sym in new_symbols:
                        self.data_store.ensure_symbol(sym)

                    # Reconnect streams
                    await self.ws_manager.unsubscribe_all()
                    await self.ws_manager.subscribe_symbols(new_symbols, stream_types)
                    await self.ws_manager.subscribe_global("!forceOrder@arr")
                    current_symbols = new_symbols

            except Exception as e:
                logger.error(f"Pair refresh error: {e}")

    async def _stats_log_loop(self):
        """Log stats periodically (for headless mode)."""
        while not self._shutdown_event.is_set():
            await asyncio.sleep(30)
            # Log signal summary
            summary = self.signal_aggregator.get_summary()
            logger.info(summary)

            # Log AI stats if available
            if self.ai_analyzer.is_available:
                ai_stats = self.ai_analyzer.get_stats()
                logger.info(
                    f"AI Stats: calls={ai_stats['total_calls']} "
                    f"cost=${ai_stats['daily_cost_usd']:.3f}"
                )

    async def shutdown(self):
        """Graceful shutdown."""
        logger.info("Shutting down...")
        await self.ws_manager.unsubscribe_all()
        await self.screener.close()
        logger.info("Shutdown complete.")

    def request_shutdown(self):
        """Request system shutdown (called from signal handler)."""
        self._shutdown_event.set()


# ─── Entry Point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Real-time Binance trading system")
    parser.add_argument("--headless", action="store_true", help="Run without dashboard")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    args = parser.parse_args()

    setup_logging(level=args.log_level, headless=args.headless)

    system = TradingSystem()

    # Handle Ctrl+C gracefully
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, system.request_shutdown)

    try:
        loop.run_until_complete(system.start(headless=args.headless))
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        loop.run_until_complete(system.shutdown())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
