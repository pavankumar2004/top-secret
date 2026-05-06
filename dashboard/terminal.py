"""
Live Terminal Dashboard — rich-based real-time display of market data.
Shows top pairs, order book imbalances, volume spikes, and trade flow.
"""

import asyncio
import logging
import time
from typing import Optional

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from data.data_store import DataStore

logger = logging.getLogger(__name__)
console = Console()


def _color_value(value: float, threshold: float = 0, positive_color: str = "green", negative_color: str = "red") -> Text:
    """Color a value based on whether it's positive or negative."""
    if value > threshold:
        return Text(f"{value:+.4f}", style=f"bold {positive_color}")
    elif value < -threshold:
        return Text(f"{value:+.4f}", style=f"bold {negative_color}")
    else:
        return Text(f"{value:+.4f}", style="dim")


def _format_usd(value: float) -> str:
    """Format a USD value with appropriate suffix."""
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.1f}M"
    elif abs(value) >= 1_000:
        return f"${value / 1_000:,.1f}K"
    else:
        return f"${value:,.0f}"


def build_main_table(data_store: DataStore) -> Table:
    """Build the main market data table."""
    table = Table(
        title="⚡ LIVE MARKET DATA — Top Pairs by Volume",
        title_style="bold cyan",
        border_style="bright_blue",
        show_lines=True,
        expand=True,
    )

    table.add_column("Symbol", style="bold white", width=12)
    table.add_column("Price", justify="right", style="yellow", width=14)
    table.add_column("Spread", justify="right", width=8)
    table.add_column("OBI-10", justify="right", width=10)
    table.add_column("OBI-20", justify="right", width=10)
    table.add_column("Buy Vol 1m", justify="right", width=12)
    table.add_column("Sell Vol 1m", justify="right", width=12)
    table.add_column("Delta 1m", justify="right", width=12)
    table.add_column("Vol Z", justify="right", width=8)
    table.add_column("OB Age", justify="right", width=8)

    snapshot = data_store.get_snapshot()

    # Sort by volume Z-score (most active first)
    sorted_symbols = sorted(
        snapshot.items(),
        key=lambda x: abs(x[1].get("vol_zscore", 0)),
        reverse=True,
    )

    for symbol, metrics in sorted_symbols:
        obi_10 = metrics["obi_10"]
        obi_20 = metrics["obi_20"]
        delta = metrics["delta_1m"]
        vol_z = metrics["vol_zscore"]
        ob_age = metrics["ob_age_ms"]

        # Color OBI
        obi_10_text = _color_value(obi_10, threshold=0.1)
        obi_20_text = _color_value(obi_20, threshold=0.1)

        # Color delta
        if delta > 0:
            delta_text = Text(_format_usd(delta), style="bold green")
        elif delta < 0:
            delta_text = Text(_format_usd(delta), style="bold red")
        else:
            delta_text = Text("$0", style="dim")

        # Color volume Z-score
        if abs(vol_z) > 3:
            vol_z_text = Text(f"{vol_z:+.1f}", style="bold magenta on dark_red")
        elif abs(vol_z) > 2:
            vol_z_text = Text(f"{vol_z:+.1f}", style="bold yellow")
        else:
            vol_z_text = Text(f"{vol_z:+.1f}", style="dim")

        # OB age coloring
        if ob_age < 0:
            age_text = Text("--", style="dim")
        elif ob_age < 500:
            age_text = Text(f"{ob_age:.0f}ms", style="green")
        elif ob_age < 2000:
            age_text = Text(f"{ob_age:.0f}ms", style="yellow")
        else:
            age_text = Text(f"{ob_age:.0f}ms", style="red")

        # Spread
        spread_bps = metrics["spread_bps"]
        if spread_bps < 1:
            spread_text = Text(f"{spread_bps:.1f}bp", style="green")
        elif spread_bps < 5:
            spread_text = Text(f"{spread_bps:.1f}bp", style="yellow")
        else:
            spread_text = Text(f"{spread_bps:.1f}bp", style="red")

        table.add_row(
            symbol.replace("USDT", ""),
            f"${metrics['price']:,.2f}" if metrics['price'] < 10000 else f"${metrics['price']:,.0f}",
            spread_text,
            obi_10_text,
            obi_20_text,
            _format_usd(metrics["buy_vol_1m"]),
            _format_usd(metrics["sell_vol_1m"]),
            delta_text,
            vol_z_text,
            age_text,
        )

    return table


def build_liquidation_panel(data_store: DataStore) -> Panel:
    """Build the recent liquidations panel."""
    liqs = data_store.get_recent_liquidations(window_seconds=300)

    if not liqs:
        content = Text("No recent liquidations", style="dim")
    else:
        table = Table(show_header=True, border_style="red", expand=True)
        table.add_column("Time", width=10)
        table.add_column("Symbol", width=12)
        table.add_column("Side", width=6)
        table.add_column("Size", justify="right", width=14)

        # Show last 10
        for liq in liqs[-10:]:
            ago = time.time() - liq["timestamp"]
            side_style = "green" if liq["side"] == "BUY" else "red"
            side_label = "SHORT🔥" if liq["side"] == "BUY" else "LONG🔥"

            table.add_row(
                f"{ago:.0f}s ago",
                liq["symbol"].replace("USDT", ""),
                Text(side_label, style=side_style),
                _format_usd(liq["notional"]),
            )

        content = table

    return Panel(
        content,
        title="🔥 Liquidations (5m)",
        border_style="red",
    )


def build_status_panel(data_store: DataStore) -> Panel:
    """Build system status panel."""
    uptime = data_store.uptime
    mins = int(uptime // 60)
    secs = int(uptime % 60)

    total_trades = sum(len(d.recent_trades) for d in data_store.symbols.values())
    active_symbols = len(data_store.symbols)

    status_text = Text()
    status_text.append("Uptime: ", style="dim")
    status_text.append(f"{mins}m {secs}s", style="bold cyan")
    status_text.append("  |  Symbols: ", style="dim")
    status_text.append(f"{active_symbols}", style="bold green")
    status_text.append("  |  Trades Stored: ", style="dim")
    status_text.append(f"{total_trades:,}", style="bold yellow")
    status_text.append("  |  Liquidations: ", style="dim")
    status_text.append(f"{len(data_store.liquidations)}", style="bold red")

    return Panel(status_text, title="📊 System Status", border_style="blue")


def build_signal_panel(data_store: DataStore) -> Panel:
    """Build a panel showing potential trading signals."""
    snapshot = data_store.get_snapshot()
    signals = []

    for symbol, metrics in snapshot.items():
        obi = metrics["obi_20"]
        vol_z = metrics["vol_zscore"]
        delta = metrics["delta_1m"]

        # OBI signal
        if abs(obi) > 0.35:
            direction = "🟢 LONG" if obi > 0 else "🔴 SHORT"
            signals.append(
                f"[OBI] {symbol.replace('USDT', '')}: {direction} bias (OBI={obi:+.3f})"
            )

        # Volume spike signal
        if abs(vol_z) > 3.0:
            signals.append(
                f"[VOL] {symbol.replace('USDT', '')}: ⚠️  VOLUME SPIKE (Z={vol_z:+.1f})"
            )

        # Strong delta signal
        if abs(delta) > 100000:  # >$100K delta in 1 minute
            direction = "🟢 BUYING" if delta > 0 else "🔴 SELLING"
            signals.append(
                f"[FLOW] {symbol.replace('USDT', '')}: {direction} pressure ({_format_usd(delta)})"
            )

    if not signals:
        content = Text("No signals detected — monitoring...", style="dim italic")
    else:
        content = Text()
        for s in signals[-8:]:  # Show last 8 signals
            if "LONG" in s or "BUYING" in s:
                content.append(s + "\n", style="green")
            elif "SHORT" in s or "SELLING" in s:
                content.append(s + "\n", style="red")
            else:
                content.append(s + "\n", style="yellow")

    return Panel(
        content,
        title="🎯 Signal Scanner",
        border_style="magenta",
    )


async def run_dashboard(data_store: DataStore, refresh_rate: float = 0.5):
    """
    Run the live terminal dashboard.
    Updates every refresh_rate seconds.
    """
    with Live(console=console, refresh_per_second=2, screen=True) as live:
        while True:
            try:
                layout = Layout()
                layout.split_column(
                    Layout(build_status_panel(data_store), size=3),
                    Layout(build_main_table(data_store), ratio=3),
                    Layout(name="bottom", size=14),
                )
                layout["bottom"].split_row(
                    Layout(build_signal_panel(data_store), ratio=2),
                    Layout(build_liquidation_panel(data_store), ratio=1),
                )

                live.update(layout)
                await asyncio.sleep(refresh_rate)

            except Exception as e:
                logger.error(f"Dashboard error: {e}")
                await asyncio.sleep(1)
