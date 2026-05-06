"""
Configuration and settings for the trading system.
All tunable parameters live here.
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class BinanceConfig:
    """Binance API configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("BINANCE_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: os.getenv("BINANCE_API_SECRET", ""))
    testnet: bool = field(default_factory=lambda: os.getenv("BINANCE_TESTNET", "true").lower() == "true")

    # WebSocket endpoints
    spot_ws_base: str = "wss://stream.binance.com:9443"
    futures_ws_base: str = "wss://fstream.binance.com"
    testnet_futures_ws_base: str = "wss://stream.binancefuture.com"

    # REST endpoints
    spot_rest_base: str = "https://api.binance.com"
    futures_rest_base: str = "https://fapi.binance.com"
    testnet_futures_rest_base: str = "https://testnet.binancefuture.com"

    @property
    def ws_base(self) -> str:
        if self.testnet:
            return self.testnet_futures_ws_base
        return self.futures_ws_base

    @property
    def rest_base(self) -> str:
        if self.testnet:
            return self.testnet_futures_rest_base
        return self.futures_rest_base


@dataclass
class GeminiConfig:
    """Gemini AI configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    model: str = "gemini-2.5-pro"
    max_tokens: int = 4096
    # Rate limiting: max calls per minute
    rate_limit: int = 10
    # Cost tracking
    max_daily_cost_usd: float = 5.0


@dataclass
class ScreenerConfig:
    """Pair screener configuration."""
    # How many top pairs to track
    top_n: int = 10
    # Only consider USDT-margined futures pairs
    quote_asset: str = "USDT"
    # Minimum 24h volume in USDT to be considered
    min_volume_usdt: float = 50_000_000
    # How often to refresh the pair rankings (seconds)
    refresh_interval: int = 300  # 5 minutes
    # Blacklisted symbols (stablecoins, low-liquidity)
    blacklist: list = field(default_factory=lambda: [
        "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT",
        "EURUSDT", "GBPUSDT",
    ])


@dataclass
class RiskConfig:
    """Risk management parameters."""
    # Maximum risk per trade as fraction of account
    max_risk_per_trade: float = 0.02  # 2%
    # Maximum simultaneous open positions
    max_positions: int = 5
    # Maximum daily loss before stopping (fraction of account)
    max_daily_loss: float = 0.05  # 5%
    # Maximum total drawdown before system shutdown
    max_drawdown: float = 0.15  # 15%
    # Default leverage
    default_leverage: int = 3
    # Maximum leverage allowed
    max_leverage: int = 5
    # Always use stop-loss
    require_stop_loss: bool = True


@dataclass
class SignalConfig:
    """Signal generation parameters."""
    # Order Book Imbalance
    obi_threshold: float = 0.35
    obi_depth_levels: int = 20

    # Volume Spike
    volume_spike_window: int = 60  # rolling window in minutes
    volume_spike_stddev: float = 3.0  # number of standard deviations

    # Funding Rate
    funding_rate_threshold: float = 0.0005  # 0.05%

    # Liquidation Cascade
    liquidation_spike_multiplier: float = 3.0


@dataclass
class Settings:
    """Master settings container."""
    binance: BinanceConfig = field(default_factory=BinanceConfig)
    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    screener: ScreenerConfig = field(default_factory=ScreenerConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)

    # Database
    db_path: str = "data/trader.db"

    # Logging
    log_level: str = "INFO"
    log_dir: str = "logs"


# Global settings instance
settings = Settings()
