"""
WebSocket Manager — manages multiple concurrent Binance WebSocket streams.
Handles connection, reconnection, and dispatching data to callbacks.
"""

import asyncio
import json
import logging
import time
from typing import Callable, Optional

import websockets
from websockets.exceptions import ConnectionClosed

from config.settings import settings

logger = logging.getLogger(__name__)


class StreamConnection:
    """Manages a single WebSocket stream connection."""

    def __init__(
        self,
        url: str,
        stream_name: str,
        callback: Callable,
        max_retries: int = 10,
        retry_delay: float = 2.0,
    ):
        self.url = url
        self.stream_name = stream_name
        self.callback = callback
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._ws = None
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._retry_count = 0
        self.messages_received = 0
        self.last_message_time = 0.0

    async def connect(self):
        """Start the stream connection loop."""
        self._running = True
        self._task = asyncio.create_task(self._run())

    async def _run(self):
        """Main connection loop with auto-reconnect."""
        while self._running:
            try:
                logger.info(f"[{self.stream_name}] Connecting to {self.url}")
                async with websockets.connect(
                    self.url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=10,
                    max_size=10 * 1024 * 1024,  # 10MB max message
                ) as ws:
                    self._ws = ws
                    self._retry_count = 0
                    logger.info(f"[{self.stream_name}] Connected")

                    async for message in ws:
                        if not self._running:
                            break
                        try:
                            data = json.loads(message)
                            self.messages_received += 1
                            self.last_message_time = time.time()
                            await self.callback(self.stream_name, data)
                        except json.JSONDecodeError:
                            logger.warning(f"[{self.stream_name}] Invalid JSON: {message[:100]}")
                        except Exception as e:
                            logger.error(f"[{self.stream_name}] Callback error: {e}")

            except ConnectionClosed as e:
                logger.warning(f"[{self.stream_name}] Connection closed: {e}")
            except Exception as e:
                logger.error(f"[{self.stream_name}] Connection error: {e}")

            if self._running:
                self._retry_count += 1
                if self._retry_count > self.max_retries:
                    logger.error(f"[{self.stream_name}] Max retries exceeded, giving up")
                    break
                delay = self.retry_delay * min(self._retry_count, 10)
                logger.info(f"[{self.stream_name}] Reconnecting in {delay:.1f}s (attempt {self._retry_count})")
                await asyncio.sleep(delay)

    async def disconnect(self):
        """Stop the stream."""
        self._running = False
        if self._ws:
            await self._ws.close()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info(f"[{self.stream_name}] Disconnected")


class WebSocketManager:
    """
    Manages multiple Binance WebSocket streams.
    
    Supports:
    - Individual symbol streams (depth, aggTrade, kline, etc.)
    - Combined streams (multiple symbols in one connection)
    - All-market streams (!ticker@arr, !forceOrder@arr)
    """

    def __init__(self):
        self.connections: dict[str, StreamConnection] = {}
        self._callbacks: dict[str, list[Callable]] = {}
        self._running = False

    def _build_futures_url(self, streams: list[str]) -> str:
        """Build the WebSocket URL for futures streams."""
        base = settings.binance.ws_base
        if len(streams) == 1:
            return f"{base}/ws/{streams[0]}"
        else:
            combined = "/".join(streams)
            return f"{base}/stream?streams={combined}"

    async def _dispatch(self, stream_name: str, data: dict):
        """Dispatch incoming data to registered callbacks."""
        # For combined streams, the data is wrapped: {"stream": "...", "data": {...}}
        if "stream" in data and "data" in data:
            actual_stream = data["stream"]
            actual_data = data["data"]
        else:
            actual_stream = stream_name
            actual_data = data

        # Call all registered callbacks for this stream type
        stream_type = self._get_stream_type(actual_stream)
        for cb in self._callbacks.get(stream_type, []):
            try:
                await cb(actual_stream, actual_data)
            except Exception as e:
                logger.error(f"Callback error for {actual_stream}: {e}")

        # Also call wildcard callbacks
        for cb in self._callbacks.get("*", []):
            try:
                await cb(actual_stream, actual_data)
            except Exception as e:
                logger.error(f"Wildcard callback error: {e}")

    def _get_stream_type(self, stream_name: str) -> str:
        """Extract the stream type from a stream name like 'btcusdt@depth20'."""
        if "@" in stream_name:
            return stream_name.split("@", 1)[1]
        return stream_name

    def on(self, stream_type: str, callback: Callable):
        """
        Register a callback for a specific stream type.
        
        Examples:
            manager.on("depth20", handle_depth)
            manager.on("aggTrade", handle_trade)
            manager.on("kline_1m", handle_kline)
            manager.on("*", handle_all)  # wildcard
        """
        if stream_type not in self._callbacks:
            self._callbacks[stream_type] = []
        self._callbacks[stream_type].append(callback)

    async def subscribe_symbol(self, symbol: str, stream_types: list[str]):
        """
        Subscribe to specific streams for a symbol.
        
        Args:
            symbol: e.g. "BTCUSDT" (will be lowercased)
            stream_types: e.g. ["depth20@100ms", "aggTrade", "kline_1m"]
        """
        sym_lower = symbol.lower()
        streams = [f"{sym_lower}@{st}" for st in stream_types]
        conn_name = f"{symbol}_combined"

        url = self._build_futures_url(streams)
        conn = StreamConnection(url, conn_name, self._dispatch)
        self.connections[conn_name] = conn
        await conn.connect()

    async def subscribe_symbols(self, symbols: list[str], stream_types: list[str]):
        """
        Subscribe to streams for multiple symbols.
        Groups into combined connections (max ~200 streams per connection).
        """
        # Binance allows up to 200 streams per combined connection
        MAX_STREAMS_PER_CONN = 200
        all_streams = []

        for symbol in symbols:
            sym_lower = symbol.lower()
            for st in stream_types:
                all_streams.append(f"{sym_lower}@{st}")

        # Split into chunks
        for i in range(0, len(all_streams), MAX_STREAMS_PER_CONN):
            chunk = all_streams[i:i + MAX_STREAMS_PER_CONN]
            conn_name = f"combined_{i // MAX_STREAMS_PER_CONN}"
            url = self._build_futures_url(chunk)
            conn = StreamConnection(url, conn_name, self._dispatch)
            self.connections[conn_name] = conn
            await conn.connect()

        logger.info(f"Subscribed to {len(all_streams)} streams for {len(symbols)} symbols")

    async def subscribe_global(self, stream_name: str):
        """
        Subscribe to a global/all-market stream.
        
        Args:
            stream_name: e.g. "!ticker@arr", "!forceOrder@arr"
        """
        url = self._build_futures_url([stream_name])
        conn = StreamConnection(url, stream_name, self._dispatch)
        self.connections[stream_name] = conn
        await conn.connect()

    async def unsubscribe_all(self):
        """Disconnect all streams."""
        tasks = [conn.disconnect() for conn in self.connections.values()]
        await asyncio.gather(*tasks, return_exceptions=True)
        self.connections.clear()
        logger.info("All streams disconnected")

    def get_stats(self) -> dict:
        """Get connection statistics."""
        stats = {}
        for name, conn in self.connections.items():
            stats[name] = {
                "messages": conn.messages_received,
                "last_msg": conn.last_message_time,
                "alive": conn._running and conn._ws is not None,
            }
        return stats
