"""
Prompt Templates — structured prompts for Gemini AI analysis.

Each prompt is designed to extract specific, actionable analysis from the model.
The model is used as an intelligent FILTER, not a price predictor.
"""

# ─── System Instructions ────────────────────────────────────────────────────────

SYSTEM_INSTRUCTION = """You are a quantitative trading analyst assistant for a cryptocurrency futures trading system on Binance.

RULES:
1. You are an ANALYTICAL FILTER, not an oracle. Never predict exact prices or guarantee outcomes.
2. Base your analysis ONLY on the data provided. Do not hallucinate market context.
3. Be concise and structured. Use bullet points.
4. Always include a confidence assessment: HIGH / MEDIUM / LOW.
5. Always include a risk assessment.
6. If the data is insufficient or ambiguous, say so clearly — "INSUFFICIENT DATA" is a valid answer.
7. Output your verdict as: APPROVE, REJECT, or HOLD (need more data).

You are analyzing REAL trading signals that may result in REAL trades. Be rigorous."""


# ─── Trade Candidate Analysis ───────────────────────────────────────────────────

TRADE_FILTER_PROMPT = """Analyze this trade candidate and decide: APPROVE, REJECT, or HOLD.

## Trade Candidate
- **Symbol**: {symbol}
- **Direction**: {direction}
- **Composite Score**: {score}/100
- **Price**: ${price:,.2f}
- **Confidence**: {confidence}

## Signal Breakdown
- **OBI Score**: {obi_score}/30 — OBI-10={obi_10:+.3f}, OBI-20={obi_20:+.3f}
- **Volume Score**: {volume_score}/25 — Z-score={vol_zscore:+.1f}, Type={spike_type}
- **Flow Score**: {flow_score}/20 — Buy ${buy_vol:,.0f} vs Sell ${sell_vol:,.0f}, Delta ${delta:+,.0f}
- **Liquidation Score**: {liq_score}/15
- **Confluence Bonus**: {confluence}/10

## Signal Reasons
{reasons}

## Questions to Answer
1. Is the OBI likely genuine demand or possible spoofing (orders at round numbers)?
2. Does the trade flow direction agree with the order book pressure?
3. Is the volume spike (if any) a breakout, fake-out, or absorption pattern?
4. What is the immediate risk? (e.g., about to hit major support/resistance)
5. Should this trade be taken NOW, or should we wait for confirmation?

## Your Verdict
Respond with EXACTLY this format:
VERDICT: [APPROVE/REJECT/HOLD]
CONFIDENCE: [HIGH/MEDIUM/LOW]
REASONING: [2-3 sentences]
RISK: [1-2 sentences]
SUGGESTED_ENTRY: [price or "current"]
SUGGESTED_SL: [price or "skip"]
SUGGESTED_TP: [price or "skip"]"""


# ─── Multi-Symbol Scan ──────────────────────────────────────────────────────────

SCAN_ANALYSIS_PROMPT = """Analyze these {n_candidates} trade candidates and rank them by conviction.

## Active Candidates
{candidates_table}

## Market Context
- Total pairs monitored: {n_symbols}
- Active signals: {n_active}
- Recent liquidations (5m): {n_liquidations}

## Questions
1. Which candidate has the highest conviction and why?
2. Are any of these signals likely to be traps (spoofing, fake breakouts)?
3. Given multiple signals firing simultaneously, what does this suggest about overall market conditions?
4. Which ONE trade would you take if you could only pick one?

Respond with:
BEST_TRADE: [symbol]
DIRECTION: [LONG/SHORT]
CONVICTION: [1-10]
REASONING: [brief explanation]
SKIP_ALL: [true/false] — set true if none look convincing"""


# ─── Spoof Detection ────────────────────────────────────────────────────────────

SPOOF_DETECTION_PROMPT = """Analyze this order book snapshot for potential spoofing.

## {symbol} Order Book (Top 20 levels)

### Bids (Buy Orders)
{bids_table}

### Asks (Sell Orders)
{asks_table}

## Analysis Criteria
1. Are there suspiciously large orders at round-number prices (e.g., $50,000, $50,500)?
2. Is the volume distribution natural or does it have artificial "walls"?
3. Does the bid/ask distribution look organic or manufactured?
4. How concentrated is the volume? (Few large orders vs many small ones)

Respond with:
SPOOF_LIKELIHOOD: [LOW/MEDIUM/HIGH]
SUSPICIOUS_LEVELS: [list of price levels]
REASONING: [brief explanation]
RECOMMENDATION: [TRUST_OBI / DISCOUNT_OBI / IGNORE_OBI]"""


# ─── Risk Assessment ────────────────────────────────────────────────────────────

RISK_ASSESSMENT_PROMPT = """Assess portfolio risk for these open positions.

## Open Positions
{positions_table}

## Current Market Data
{market_data}

## Questions
1. Are any positions highly correlated (will they all lose at once)?
2. What is the worst-case scenario if the market reverses?
3. Should any positions be reduced or closed?
4. Is the overall portfolio risk acceptable?

Respond with:
OVERALL_RISK: [LOW/MEDIUM/HIGH/CRITICAL]
ACTION: [HOLD_ALL / REDUCE_RISK / CLOSE_SPECIFIC]
SPECIFIC_ACTIONS: [list any specific position changes]"""


def format_trade_filter(candidate) -> str:
    """Format a TradeCandidate into the trade filter prompt."""
    obi_10 = candidate.obi_signal.obi_10 if candidate.obi_signal else 0
    obi_20 = candidate.obi_signal.obi_20 if candidate.obi_signal else 0
    vol_z = candidate.volume_signal.zscore if candidate.volume_signal else 0
    spike_type = candidate.volume_signal.spike_type if candidate.volume_signal else "NONE"

    reasons_text = "\n".join(f"- {r}" for r in candidate.reasons)

    return TRADE_FILTER_PROMPT.format(
        symbol=candidate.symbol,
        direction=candidate.direction,
        score=candidate.composite_score,
        price=candidate.price,
        confidence=candidate.confidence,
        obi_score=candidate.obi_score,
        obi_10=obi_10,
        obi_20=obi_20,
        volume_score=candidate.volume_score,
        vol_zscore=vol_z,
        spike_type=spike_type,
        flow_score=candidate.flow_score,
        buy_vol=candidate.buy_volume_1m,
        sell_vol=candidate.sell_volume_1m,
        delta=candidate.delta_1m,
        liq_score=candidate.liquidation_score,
        confluence=candidate.confluence_bonus,
        reasons=reasons_text,
    )


def format_scan_analysis(candidates: list, n_symbols: int, n_liquidations: int) -> str:
    """Format multiple candidates into the scan analysis prompt."""
    lines = []
    for i, c in enumerate(candidates[:8], 1):
        lines.append(
            f"{i}. {c.symbol:12s} | {c.direction:6s} | Score={c.composite_score:5.1f} | "
            f"${c.price:>10,.2f} | {c.confidence}"
        )
        for r in c.reasons:
            lines.append(f"   → {r}")

    return SCAN_ANALYSIS_PROMPT.format(
        n_candidates=len(candidates),
        candidates_table="\n".join(lines),
        n_symbols=n_symbols,
        n_active=len([c for c in candidates if c.is_actionable]),
        n_liquidations=n_liquidations,
    )


def format_spoof_detection(symbol: str, order_book) -> str:
    """Format order book for spoof detection analysis."""
    bid_lines = []
    for i, b in enumerate(order_book.bids[:20]):
        flag = " ⚠️" if b.quantity * b.price > 100000 else ""  # Flag large orders
        bid_lines.append(f"  {i+1:2d}. ${b.price:>12,.2f} | {b.quantity:>12,.4f} | ${b.quantity * b.price:>12,.0f}{flag}")

    ask_lines = []
    for i, a in enumerate(order_book.asks[:20]):
        flag = " ⚠️" if a.quantity * a.price > 100000 else ""
        ask_lines.append(f"  {i+1:2d}. ${a.price:>12,.2f} | {a.quantity:>12,.4f} | ${a.quantity * a.price:>12,.0f}{flag}")

    return SPOOF_DETECTION_PROMPT.format(
        symbol=symbol,
        bids_table="\n".join(bid_lines),
        asks_table="\n".join(ask_lines),
    )
