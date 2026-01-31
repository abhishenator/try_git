#!/usr/bin/env python3
"""
Stock Momentum Filter - Identifies stocks showing early signs of a big run.

Based on:
- CANSLIM methodology (William O'Neil)
- Volatility Contraction Pattern (Mark Minervini)
- Technical momentum indicators
- Relative strength analysis

Usage:
    python stock_momentum_filter.py [--top N] [--sectors] [--verbose]
"""

import argparse
import warnings
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional
import sys

warnings.filterwarnings('ignore')

try:
    import yfinance as yf
    import pandas as pd
    import numpy as np
except ImportError as e:
    print(f"Missing required package: {e}")
    print("Install with: pip install yfinance pandas numpy")
    sys.exit(1)


# ============================================================================
# CONFIGURATION
# ============================================================================

# Universe of stocks to scan (can be expanded)
# Major liquid stocks + growth candidates
STOCK_UNIVERSE = [
    # Mega-cap Tech
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "ORCL", "CRM",
    # Semiconductors
    "AMD", "INTC", "QCOM", "MU", "AMAT", "LRCX", "KLAC", "MRVL", "ON", "MCHP",
    # Software/Cloud
    "NOW", "ADBE", "PANW", "CRWD", "SNOW", "DDOG", "NET", "ZS", "FTNT", "TEAM",
    # Internet/E-commerce
    "SHOP", "SQ", "PYPL", "COIN", "MELI", "SE", "UBER", "LYFT", "DASH", "ABNB",
    # Healthcare/Biotech
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "PFE", "TMO", "DHR", "ISRG", "VRTX",
    # Financials
    "JPM", "V", "MA", "GS", "MS", "BLK", "SCHW", "AXP", "C", "BAC",
    # Consumer
    "COST", "WMT", "TGT", "HD", "LOW", "NKE", "SBUX", "MCD", "CMG", "LULU",
    # Industrials
    "CAT", "DE", "GE", "RTX", "HON", "UNP", "UPS", "FDX", "BA", "LMT",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG", "OXY", "PXD", "MPC", "VLO", "PSX",
    # High-growth/Momentum candidates
    "PLTR", "ARM", "SMCI", "CELH", "AXON", "TTD", "HUBS", "WDAY", "VEEV", "CDNS",
    "SNPS", "ANSS", "CPRT", "ODFL", "DECK", "FICO", "MPWR", "ENPH", "SEDG", "FSLR",
    # Recent IPOs / Hot sectors
    "IONQ", "RGTI", "QUBT", "RKLB", "LUNR", "RDDT", "DUOL", "APP", "TOST", "BROS",
]

# Sector ETFs for sector momentum analysis
SECTOR_ETFS = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLV": "Healthcare",
    "XLE": "Energy",
    "XLI": "Industrials",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLB": "Materials",
    "XLU": "Utilities",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
    # Thematic ETFs
    "SMH": "Semiconductors",
    "IBB": "Biotech",
    "ARKK": "Innovation",
    "KWEB": "China Internet",
    "TAN": "Solar",
    "ICLN": "Clean Energy",
    "HACK": "Cybersecurity",
    "SOXX": "Semiconductors (SOXX)",
    "IGV": "Software",
    "XBI": "Biotech (Equal Weight)",
}


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class StockScore:
    """Holds scoring results for a stock."""
    symbol: str
    name: str = ""
    price: float = 0.0

    # Individual scores (0-100 scale for each)
    trend_template_score: float = 0.0
    relative_strength_score: float = 0.0
    volume_score: float = 0.0
    vcp_score: float = 0.0
    momentum_score: float = 0.0
    base_quality_score: float = 0.0

    # Composite score
    total_score: float = 0.0

    # Key metrics for display
    rs_rating: float = 0.0
    distance_from_high: float = 0.0
    volume_ratio: float = 0.0
    adr_percent: float = 0.0  # Average Daily Range %
    consolidation_days: int = 0

    # Flags
    near_pivot: bool = False
    rs_new_high: bool = False
    volume_dry_up: bool = False
    above_all_mas: bool = False

    # Additional info
    signals: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


# ============================================================================
# TECHNICAL ANALYSIS FUNCTIONS
# ============================================================================

def calculate_sma(prices: pd.Series, period: int) -> pd.Series:
    """Calculate Simple Moving Average."""
    return prices.rolling(window=period, min_periods=period).mean()


def calculate_ema(prices: pd.Series, period: int) -> pd.Series:
    """Calculate Exponential Moving Average."""
    return prices.ewm(span=period, adjust=False).mean()


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Relative Strength Index."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calculate_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Average Directional Index (ADX)."""
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()

    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

    plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)

    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.rolling(window=period).mean()

    return adx


def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Average True Range."""
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def calculate_macd(prices: pd.Series) -> tuple:
    """Calculate MACD and Signal line."""
    ema12 = calculate_ema(prices, 12)
    ema26 = calculate_ema(prices, 26)
    macd_line = ema12 - ema26
    signal_line = calculate_ema(macd_line, 9)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


# ============================================================================
# RELATIVE STRENGTH CALCULATION
# ============================================================================

def calculate_relative_strength(stock_prices: pd.Series, benchmark_prices: pd.Series) -> dict:
    """
    Calculate relative strength rating comparing stock to benchmark.
    Uses weighted average of different time periods (similar to IBD RS Rating).
    """
    result = {
        'rs_rating': 0,
        'rs_line': None,
        'rs_new_high': False,
        'rs_slope': 0
    }

    if len(stock_prices) < 252 or len(benchmark_prices) < 252:
        return result

    # Calculate RS Line (stock price / benchmark price)
    rs_line = stock_prices / benchmark_prices
    result['rs_line'] = rs_line

    # Check if RS Line is at/near 52-week high
    rs_52w_high = rs_line.rolling(252).max()
    if len(rs_52w_high) > 0 and not pd.isna(rs_52w_high.iloc[-1]):
        current_rs = rs_line.iloc[-1]
        rs_high = rs_52w_high.iloc[-1]
        if current_rs >= rs_high * 0.97:  # Within 3% of RS high
            result['rs_new_high'] = True

    # Calculate performance over different periods
    periods = [63, 126, 189, 252]  # ~3mo, 6mo, 9mo, 12mo
    weights = [0.4, 0.3, 0.2, 0.1]  # More weight on recent performance

    stock_returns = []
    bench_returns = []

    for period in periods:
        if len(stock_prices) > period and len(benchmark_prices) > period:
            stock_ret = (stock_prices.iloc[-1] / stock_prices.iloc[-period] - 1) * 100
            bench_ret = (benchmark_prices.iloc[-1] / benchmark_prices.iloc[-period] - 1) * 100
            stock_returns.append(stock_ret)
            bench_returns.append(bench_ret)
        else:
            stock_returns.append(0)
            bench_returns.append(0)

    # Calculate weighted relative performance
    weighted_rs = 0
    for i, (stock_ret, bench_ret, weight) in enumerate(zip(stock_returns, bench_returns, weights)):
        relative_perf = stock_ret - bench_ret
        weighted_rs += relative_perf * weight

    # Convert to 1-99 rating (similar to IBD)
    # Assume typical range of -50 to +50 for relative performance
    rs_rating = min(99, max(1, 50 + weighted_rs))
    result['rs_rating'] = rs_rating

    # Calculate RS Line slope (trend)
    if len(rs_line) >= 20:
        recent_rs = rs_line.iloc[-20:]
        x = np.arange(len(recent_rs))
        slope, _ = np.polyfit(x, recent_rs.values, 1)
        result['rs_slope'] = slope

    return result


# ============================================================================
# TREND TEMPLATE ANALYSIS (Minervini)
# ============================================================================

def check_trend_template(df: pd.DataFrame) -> dict:
    """
    Check Mark Minervini's Trend Template criteria.
    Returns score and individual checks.
    """
    result = {
        'score': 0,
        'checks': {},
        'above_all_mas': False
    }

    if len(df) < 200:
        return result

    close = df['Close']
    current_price = close.iloc[-1]

    # Calculate moving averages
    sma_50 = calculate_sma(close, 50).iloc[-1]
    sma_150 = calculate_sma(close, 150).iloc[-1]
    sma_200 = calculate_sma(close, 200).iloc[-1]
    sma_200_20d_ago = calculate_sma(close, 200).iloc[-20] if len(df) > 220 else sma_200

    # 52-week high/low
    high_52w = df['High'].iloc[-252:].max()
    low_52w = df['Low'].iloc[-252:].min()

    checks = {}
    score = 0

    # 1. Price > 50 SMA (15 points)
    checks['price_above_50sma'] = current_price > sma_50
    if checks['price_above_50sma']:
        score += 15

    # 2. Price > 150 SMA (15 points)
    checks['price_above_150sma'] = current_price > sma_150
    if checks['price_above_150sma']:
        score += 15

    # 3. Price > 200 SMA (15 points)
    checks['price_above_200sma'] = current_price > sma_200
    if checks['price_above_200sma']:
        score += 15

    # 4. 50 SMA > 150 SMA > 200 SMA (15 points)
    checks['ma_stacking'] = sma_50 > sma_150 > sma_200
    if checks['ma_stacking']:
        score += 15

    # 5. 200 SMA trending up (10 points)
    checks['200sma_rising'] = sma_200 > sma_200_20d_ago
    if checks['200sma_rising']:
        score += 10

    # 6. Price within 25% of 52-week high (15 points)
    distance_from_high = (high_52w - current_price) / high_52w * 100
    checks['near_52w_high'] = distance_from_high <= 25
    if checks['near_52w_high']:
        score += 15

    # 7. Price at least 30% above 52-week low (15 points)
    above_low_pct = (current_price - low_52w) / low_52w * 100
    checks['above_52w_low'] = above_low_pct >= 30
    if checks['above_52w_low']:
        score += 15

    result['score'] = score
    result['checks'] = checks
    result['above_all_mas'] = all([
        checks.get('price_above_50sma', False),
        checks.get('price_above_150sma', False),
        checks.get('price_above_200sma', False)
    ])
    result['distance_from_high'] = distance_from_high

    return result


# ============================================================================
# VOLUME ANALYSIS
# ============================================================================

def analyze_volume(df: pd.DataFrame) -> dict:
    """
    Analyze volume patterns for signs of accumulation and breakout potential.
    """
    result = {
        'score': 0,
        'volume_ratio': 0,
        'volume_dry_up': False,
        'up_down_volume_ratio': 0,
        'accumulation_days': 0
    }

    if len(df) < 50:
        return result

    close = df['Close']
    volume = df['Volume']

    # Current volume vs 50-day average
    avg_volume_50 = volume.iloc[-50:].mean()
    recent_volume_5 = volume.iloc[-5:].mean()
    result['volume_ratio'] = recent_volume_5 / avg_volume_50 if avg_volume_50 > 0 else 1

    score = 0

    # 1. Volume dry-up check (low volume = potential pivot point) - 25 points
    # Looking for volume < 75% of 50-day average in last 5 days
    if result['volume_ratio'] < 0.75:
        score += 25
        result['volume_dry_up'] = True
    elif result['volume_ratio'] < 0.9:
        score += 15
        result['volume_dry_up'] = True

    # 2. Up/Down volume ratio - 30 points
    last_20 = df.iloc[-20:]
    up_days = last_20[last_20['Close'] > last_20['Open']]
    down_days = last_20[last_20['Close'] < last_20['Open']]

    up_volume = up_days['Volume'].sum() if len(up_days) > 0 else 0
    down_volume = down_days['Volume'].sum() if len(down_days) > 0 else 1

    up_down_ratio = up_volume / down_volume if down_volume > 0 else 1
    result['up_down_volume_ratio'] = up_down_ratio

    if up_down_ratio > 1.5:
        score += 30
    elif up_down_ratio > 1.2:
        score += 20
    elif up_down_ratio > 1.0:
        score += 10

    # 3. Accumulation days (big volume on up days) - 25 points
    price_change = close.pct_change()
    volume_vs_avg = volume / volume.rolling(50).mean()

    accum_days = ((price_change > 0.01) & (volume_vs_avg > 1.5)).iloc[-20:].sum()
    result['accumulation_days'] = int(accum_days)

    if accum_days >= 4:
        score += 25
    elif accum_days >= 2:
        score += 15
    elif accum_days >= 1:
        score += 8

    # 4. No distribution days (big volume on down days) penalty - up to 20 points
    distrib_days = ((price_change < -0.02) & (volume_vs_avg > 1.5)).iloc[-20:].sum()
    if distrib_days == 0:
        score += 20
    elif distrib_days <= 1:
        score += 10

    result['score'] = min(100, score)

    return result


# ============================================================================
# VCP (VOLATILITY CONTRACTION PATTERN) DETECTION
# ============================================================================

def detect_vcp(df: pd.DataFrame) -> dict:
    """
    Detect Volatility Contraction Pattern (VCP) characteristics.
    Looking for:
    - Decreasing volatility over time
    - Tightening price range
    - Lower volume as base forms
    """
    result = {
        'score': 0,
        'contractions': 0,
        'current_range_pct': 0,
        'volatility_declining': False,
        'tight_action': False
    }

    if len(df) < 50:
        return result

    high = df['High']
    low = df['Low']
    close = df['Close']

    score = 0

    # Calculate Average True Range over different periods
    atr_20 = calculate_atr(high, low, close, 20).iloc[-1]
    atr_10 = calculate_atr(high, low, close, 10).iloc[-1]
    atr_5 = calculate_atr(high, low, close, 5).iloc[-1]

    current_price = close.iloc[-1]

    # ATR as percentage of price
    atr_pct_20 = (atr_20 / current_price) * 100 if current_price > 0 else 0
    atr_pct_10 = (atr_10 / current_price) * 100 if current_price > 0 else 0
    atr_pct_5 = (atr_5 / current_price) * 100 if current_price > 0 else 0

    # 1. Volatility declining (ATR getting smaller) - 30 points
    if atr_pct_5 < atr_pct_10 < atr_pct_20:
        score += 30
        result['volatility_declining'] = True
    elif atr_pct_5 < atr_pct_20:
        score += 15
        result['volatility_declining'] = True

    # 2. Check for price contractions (swing highs getting lower, swing lows getting higher)
    # Look at 10-day rolling max/min over different periods
    contractions = 0

    for i, period in enumerate([40, 30, 20, 10]):
        if len(df) > period + 10:
            period_high = df['High'].iloc[-(period+10):-period].max()
            period_low = df['Low'].iloc[-(period+10):-period].min()
            period_range = (period_high - period_low) / period_high * 100 if period_high > 0 else 0

            if i > 0:
                if period_range < prev_range:
                    contractions += 1
            prev_range = period_range

    result['contractions'] = contractions
    if contractions >= 3:
        score += 25
    elif contractions >= 2:
        score += 15
    elif contractions >= 1:
        score += 8

    # 3. Current tight action (last 5 days range < 5%) - 25 points
    last_5_high = df['High'].iloc[-5:].max()
    last_5_low = df['Low'].iloc[-5:].min()
    last_5_range = (last_5_high - last_5_low) / last_5_low * 100 if last_5_low > 0 else 0
    result['current_range_pct'] = last_5_range

    if last_5_range < 3:
        score += 25
        result['tight_action'] = True
    elif last_5_range < 5:
        score += 15
        result['tight_action'] = True
    elif last_5_range < 8:
        score += 8

    # 4. Price closing near top of recent range - 20 points
    last_20_high = df['High'].iloc[-20:].max()
    last_20_low = df['Low'].iloc[-20:].min()
    range_position = (current_price - last_20_low) / (last_20_high - last_20_low) if (last_20_high - last_20_low) > 0 else 0.5

    if range_position > 0.8:
        score += 20
    elif range_position > 0.6:
        score += 12
    elif range_position > 0.5:
        score += 5

    result['score'] = min(100, score)

    return result


# ============================================================================
# MOMENTUM INDICATORS
# ============================================================================

def analyze_momentum(df: pd.DataFrame) -> dict:
    """
    Analyze momentum indicators (RSI, ADX, MACD).
    Looking for stocks with building momentum, not already overbought.
    """
    result = {
        'score': 0,
        'rsi': 0,
        'adx': 0,
        'macd_bullish': False,
        'momentum_building': False
    }

    if len(df) < 50:
        return result

    close = df['Close']
    high = df['High']
    low = df['Low']

    score = 0

    # 1. RSI Analysis - 35 points
    rsi = calculate_rsi(close, 14)
    current_rsi = rsi.iloc[-1]
    result['rsi'] = current_rsi

    # Ideal RSI is 50-70 (strong but not overbought)
    if 55 <= current_rsi <= 70:
        score += 35
        result['momentum_building'] = True
    elif 50 <= current_rsi <= 55:
        score += 25
    elif 70 < current_rsi <= 80:
        score += 15  # Strong but potentially overbought
    elif 45 <= current_rsi < 50:
        score += 20  # Neutral, could go either way

    # 2. ADX Analysis (Trend Strength) - 35 points
    adx = calculate_adx(high, low, close, 14)
    current_adx = adx.iloc[-1] if not pd.isna(adx.iloc[-1]) else 0
    result['adx'] = current_adx

    if current_adx > 25:
        score += 35  # Strong trend
    elif current_adx > 20:
        score += 25  # Emerging trend
    elif current_adx > 15:
        score += 15  # Weak trend forming

    # 3. MACD Analysis - 30 points
    macd_line, signal_line, histogram = calculate_macd(close)

    if len(macd_line) > 1:
        current_macd = macd_line.iloc[-1]
        current_signal = signal_line.iloc[-1]
        current_hist = histogram.iloc[-1]
        prev_hist = histogram.iloc[-2]

        # MACD above signal line
        if current_macd > current_signal:
            score += 15
            result['macd_bullish'] = True

        # Histogram increasing (momentum accelerating)
        if current_hist > prev_hist and current_hist > 0:
            score += 15
            result['momentum_building'] = True
        elif current_hist > prev_hist:
            score += 8  # Improving but still negative

    result['score'] = min(100, score)

    return result


# ============================================================================
# BASE/CONSOLIDATION ANALYSIS
# ============================================================================

def analyze_base(df: pd.DataFrame) -> dict:
    """
    Analyze the quality of the current base/consolidation.
    """
    result = {
        'score': 0,
        'base_length_days': 0,
        'base_depth_pct': 0,
        'near_pivot': False,
        'constructive': False
    }

    if len(df) < 50:
        return result

    close = df['Close']
    high = df['High']
    low = df['Low']

    current_price = close.iloc[-1]

    # Find recent high (potential base start)
    lookback = min(100, len(df))
    recent_high = high.iloc[-lookback:].max()
    recent_high_idx = high.iloc[-lookback:].idxmax()

    # Find low since that high
    idx_pos = df.index.get_loc(recent_high_idx)
    if idx_pos < len(df) - 1:
        low_since_high = low.iloc[idx_pos:].min()
        base_depth = (recent_high - low_since_high) / recent_high * 100
        base_length = len(df) - idx_pos
    else:
        base_depth = 0
        base_length = 0

    result['base_length_days'] = base_length
    result['base_depth_pct'] = base_depth

    score = 0

    # 1. Base length (7-65 days ideal for VCP) - 30 points
    if 7 <= base_length <= 65:
        score += 30
        result['constructive'] = True
    elif base_length < 7:
        score += 10  # Too short, might be forming
    elif base_length <= 100:
        score += 20  # Longer base, still okay

    # 2. Base depth (shallow is better, < 25% ideal) - 35 points
    if base_depth <= 15:
        score += 35
        result['constructive'] = True
    elif base_depth <= 25:
        score += 25
    elif base_depth <= 35:
        score += 15

    # 3. Near pivot point (within 5% of recent high) - 35 points
    distance_from_pivot = (recent_high - current_price) / recent_high * 100
    if distance_from_pivot <= 3:
        score += 35
        result['near_pivot'] = True
    elif distance_from_pivot <= 5:
        score += 25
        result['near_pivot'] = True
    elif distance_from_pivot <= 10:
        score += 15

    result['score'] = min(100, score)

    return result


# ============================================================================
# MAIN SCORING ENGINE
# ============================================================================

def score_stock(symbol: str, benchmark_data: pd.DataFrame, verbose: bool = False) -> Optional[StockScore]:
    """
    Calculate comprehensive score for a single stock.
    """
    try:
        # Fetch stock data
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="1y")

        if len(df) < 50:
            if verbose:
                print(f"  {symbol}: Insufficient data ({len(df)} days)")
            return None

        # Get stock info
        try:
            info = ticker.info
            name = info.get('shortName', symbol)
        except:
            name = symbol

        current_price = df['Close'].iloc[-1]

        # Initialize score object
        stock_score = StockScore(
            symbol=symbol,
            name=name,
            price=current_price
        )

        # 1. Trend Template Analysis (20% weight)
        trend_result = check_trend_template(df)
        stock_score.trend_template_score = trend_result['score']
        stock_score.above_all_mas = trend_result.get('above_all_mas', False)
        stock_score.distance_from_high = trend_result.get('distance_from_high', 0)

        # 2. Relative Strength Analysis (20% weight)
        rs_result = calculate_relative_strength(df['Close'], benchmark_data['Close'])
        stock_score.relative_strength_score = rs_result['rs_rating']
        stock_score.rs_rating = rs_result['rs_rating']
        stock_score.rs_new_high = rs_result.get('rs_new_high', False)

        # 3. Volume Analysis (20% weight)
        volume_result = analyze_volume(df)
        stock_score.volume_score = volume_result['score']
        stock_score.volume_ratio = volume_result.get('volume_ratio', 1)
        stock_score.volume_dry_up = volume_result.get('volume_dry_up', False)

        # 4. VCP Detection (15% weight)
        vcp_result = detect_vcp(df)
        stock_score.vcp_score = vcp_result['score']

        # 5. Momentum Analysis (15% weight)
        momentum_result = analyze_momentum(df)
        stock_score.momentum_score = momentum_result['score']

        # 6. Base Quality (10% weight)
        base_result = analyze_base(df)
        stock_score.base_quality_score = base_result['score']
        stock_score.near_pivot = base_result.get('near_pivot', False)
        stock_score.consolidation_days = base_result.get('base_length_days', 0)

        # Calculate ADR% (Average Daily Range as % of price)
        atr = calculate_atr(df['High'], df['Low'], df['Close'], 14).iloc[-1]
        stock_score.adr_percent = (atr / current_price) * 100 if current_price > 0 else 0

        # Calculate weighted total score
        stock_score.total_score = (
            stock_score.trend_template_score * 0.20 +
            stock_score.relative_strength_score * 0.20 +
            stock_score.volume_score * 0.20 +
            stock_score.vcp_score * 0.15 +
            stock_score.momentum_score * 0.15 +
            stock_score.base_quality_score * 0.10
        )

        # Add signals
        if stock_score.rs_new_high:
            stock_score.signals.append("RS New High")
        if stock_score.near_pivot:
            stock_score.signals.append("Near Pivot")
        if stock_score.volume_dry_up:
            stock_score.signals.append("Volume Dry-Up")
        if stock_score.above_all_mas:
            stock_score.signals.append("Above All MAs")
        if vcp_result.get('tight_action', False):
            stock_score.signals.append("Tight Action")
        if momentum_result.get('momentum_building', False):
            stock_score.signals.append("Momentum Building")

        # Add warnings
        if stock_score.distance_from_high > 20:
            stock_score.warnings.append("Far from highs")
        if momentum_result.get('rsi', 0) > 75:
            stock_score.warnings.append("Overbought")
        if volume_result.get('up_down_volume_ratio', 1) < 0.8:
            stock_score.warnings.append("Distribution")

        return stock_score

    except Exception as e:
        if verbose:
            print(f"  {symbol}: Error - {str(e)[:50]}")
        return None


def score_sector_etf(symbol: str, sector_name: str, benchmark_data: pd.DataFrame) -> Optional[StockScore]:
    """Score a sector ETF for momentum."""
    score = score_stock(symbol, benchmark_data, verbose=False)
    if score:
        score.name = sector_name
    return score


# ============================================================================
# DISPLAY FUNCTIONS
# ============================================================================

def print_header():
    """Print the report header."""
    print("\n" + "=" * 90)
    print("  STOCK MOMENTUM FILTER - Early Breakout Detection")
    print("  Methodology: CANSLIM + VCP + Relative Strength + Volume Analysis")
    print("=" * 90)
    print(f"  Scan Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 90)


def print_stock_table(stocks: list[StockScore], title: str):
    """Print stocks in a formatted table."""
    print(f"\n{'=' * 90}")
    print(f"  {title}")
    print(f"{'=' * 90}")

    # Header
    print(f"\n{'Rank':<5} {'Symbol':<7} {'Score':>7} {'RS':>5} {'%High':>6} {'ADR%':>5} {'Signals':<40}")
    print("-" * 90)

    for i, stock in enumerate(stocks, 1):
        signals = ", ".join(stock.signals[:3]) if stock.signals else "-"
        print(f"{i:<5} {stock.symbol:<7} {stock.total_score:>7.1f} {stock.rs_rating:>5.0f} "
              f"{stock.distance_from_high:>5.1f}% {stock.adr_percent:>5.1f} {signals:<40}")

    print("-" * 90)


def print_detailed_analysis(stock: StockScore):
    """Print detailed analysis for a single stock."""
    print(f"\n  Detailed Analysis: {stock.symbol} - {stock.name}")
    print(f"  " + "-" * 60)
    print(f"  Price: ${stock.price:.2f}")
    print(f"  Total Score: {stock.total_score:.1f}/100")
    print()
    print(f"  Component Scores:")
    print(f"    Trend Template:    {stock.trend_template_score:.1f}/100")
    print(f"    Relative Strength: {stock.relative_strength_score:.1f}/100")
    print(f"    Volume Analysis:   {stock.volume_score:.1f}/100")
    print(f"    VCP Pattern:       {stock.vcp_score:.1f}/100")
    print(f"    Momentum:          {stock.momentum_score:.1f}/100")
    print(f"    Base Quality:      {stock.base_quality_score:.1f}/100")
    print()
    print(f"  Key Metrics:")
    print(f"    RS Rating:         {stock.rs_rating:.0f}")
    print(f"    Distance from High: {stock.distance_from_high:.1f}%")
    print(f"    Volume Ratio:      {stock.volume_ratio:.2f}x avg")
    print(f"    ADR%:              {stock.adr_percent:.2f}%")
    print(f"    Consolidation:     {stock.consolidation_days} days")
    print()
    if stock.signals:
        print(f"  Bullish Signals: {', '.join(stock.signals)}")
    if stock.warnings:
        print(f"  Warnings: {', '.join(stock.warnings)}")


def print_legend():
    """Print explanation of metrics."""
    print("\n" + "=" * 90)
    print("  LEGEND & METHODOLOGY")
    print("=" * 90)
    print("""
  Score Weights:
    - Trend Template (20%): Minervini's criteria - price vs MAs, distance from highs
    - Relative Strength (20%): Performance vs S&P 500, RS line position
    - Volume Analysis (20%): Accumulation/distribution, volume dry-up
    - VCP Pattern (15%): Volatility contraction, tightening price action
    - Momentum (15%): RSI, ADX, MACD alignment
    - Base Quality (10%): Consolidation length, depth, position in base

  Key Signals:
    - RS New High: Relative strength line at 52-week high (outperformance)
    - Near Pivot: Price within 5% of breakout point
    - Volume Dry-Up: Low volume indicating selling exhaustion
    - Tight Action: Price range contracting (building energy)
    - Momentum Building: RSI/MACD showing increasing strength

  Ideal Setup:
    - Total Score > 70
    - RS Rating > 80
    - Distance from High < 10%
    - Multiple bullish signals
    - No distribution warnings
""")


# ============================================================================
# DEMO DATA GENERATION
# ============================================================================

def generate_demo_data(symbol: str, days: int = 300) -> pd.DataFrame:
    """
    Generate realistic demo OHLCV data for testing when API is unavailable.
    """
    np.random.seed(hash(symbol) % 2**32)

    # Base price varies by symbol
    base_price = 50 + (hash(symbol) % 400)

    # Generate price series with trend and volatility
    dates = pd.date_range(end=datetime.now(), periods=days, freq='B')
    actual_days = len(dates)

    # Random walk with drift
    returns = np.random.normal(0.0005, 0.02, actual_days)  # Slight upward drift

    # Add some trending behavior
    trend = np.sin(np.linspace(0, 4*np.pi, actual_days)) * 0.001
    returns = returns + trend

    prices = base_price * np.cumprod(1 + returns)

    # Generate OHLC from close
    daily_volatility = prices * 0.015

    df = pd.DataFrame({
        'Open': prices * (1 + np.random.uniform(-0.005, 0.005, actual_days)),
        'High': prices + np.abs(np.random.normal(0, 1, actual_days)) * daily_volatility,
        'Low': prices - np.abs(np.random.normal(0, 1, actual_days)) * daily_volatility,
        'Close': prices,
        'Volume': np.random.randint(1000000, 50000000, actual_days)
    }, index=dates)

    # Ensure High >= Open, Close, Low and Low <= Open, Close, High
    df['High'] = df[['Open', 'High', 'Close']].max(axis=1)
    df['Low'] = df[['Open', 'Low', 'Close']].min(axis=1)

    return df


def score_stock_demo(symbol: str, benchmark_data: pd.DataFrame, verbose: bool = False) -> Optional[StockScore]:
    """
    Score a stock using demo data (for testing).
    """
    try:
        df = generate_demo_data(symbol)

        if len(df) < 50:
            return None

        current_price = df['Close'].iloc[-1]

        # Initialize score object
        stock_score = StockScore(
            symbol=symbol,
            name=f"{symbol} Inc.",
            price=current_price
        )

        # 1. Trend Template Analysis
        trend_result = check_trend_template(df)
        stock_score.trend_template_score = trend_result['score']
        stock_score.above_all_mas = trend_result.get('above_all_mas', False)
        stock_score.distance_from_high = trend_result.get('distance_from_high', 0)

        # 2. Relative Strength Analysis
        rs_result = calculate_relative_strength(df['Close'], benchmark_data['Close'])
        stock_score.relative_strength_score = rs_result['rs_rating']
        stock_score.rs_rating = rs_result['rs_rating']
        stock_score.rs_new_high = rs_result.get('rs_new_high', False)

        # 3. Volume Analysis
        volume_result = analyze_volume(df)
        stock_score.volume_score = volume_result['score']
        stock_score.volume_ratio = volume_result.get('volume_ratio', 1)
        stock_score.volume_dry_up = volume_result.get('volume_dry_up', False)

        # 4. VCP Detection
        vcp_result = detect_vcp(df)
        stock_score.vcp_score = vcp_result['score']

        # 5. Momentum Analysis
        momentum_result = analyze_momentum(df)
        stock_score.momentum_score = momentum_result['score']

        # 6. Base Quality
        base_result = analyze_base(df)
        stock_score.base_quality_score = base_result['score']
        stock_score.near_pivot = base_result.get('near_pivot', False)
        stock_score.consolidation_days = base_result.get('base_length_days', 0)

        # Calculate ADR%
        atr = calculate_atr(df['High'], df['Low'], df['Close'], 14).iloc[-1]
        stock_score.adr_percent = (atr / current_price) * 100 if current_price > 0 else 0

        # Calculate weighted total score
        stock_score.total_score = (
            stock_score.trend_template_score * 0.20 +
            stock_score.relative_strength_score * 0.20 +
            stock_score.volume_score * 0.20 +
            stock_score.vcp_score * 0.15 +
            stock_score.momentum_score * 0.15 +
            stock_score.base_quality_score * 0.10
        )

        # Add signals
        if stock_score.rs_new_high:
            stock_score.signals.append("RS New High")
        if stock_score.near_pivot:
            stock_score.signals.append("Near Pivot")
        if stock_score.volume_dry_up:
            stock_score.signals.append("Volume Dry-Up")
        if stock_score.above_all_mas:
            stock_score.signals.append("Above All MAs")
        if vcp_result.get('tight_action', False):
            stock_score.signals.append("Tight Action")
        if momentum_result.get('momentum_building', False):
            stock_score.signals.append("Momentum Building")

        # Add warnings
        if stock_score.distance_from_high > 20:
            stock_score.warnings.append("Far from highs")
        if momentum_result.get('rsi', 0) > 75:
            stock_score.warnings.append("Overbought")
        if volume_result.get('up_down_volume_ratio', 1) < 0.8:
            stock_score.warnings.append("Distribution")

        return stock_score

    except Exception as e:
        if verbose:
            print(f"  {symbol}: Error - {str(e)[:50]}")
        return None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Stock Momentum Filter - Find stocks about to break out",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python stock_momentum_filter.py              # Show top 10 stocks
  python stock_momentum_filter.py --top 20     # Show top 20 stocks
  python stock_momentum_filter.py --sectors    # Include sector ETF analysis
  python stock_momentum_filter.py -v           # Verbose output with progress
  python stock_momentum_filter.py --legend     # Show methodology explanation
        """
    )

    parser.add_argument('--top', '-n', type=int, default=10,
                        help='Number of top stocks to display (default: 10)')
    parser.add_argument('--sectors', '-s', action='store_true',
                        help='Include sector ETF analysis')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show detailed progress and analysis')
    parser.add_argument('--legend', '-l', action='store_true',
                        help='Show methodology and legend')
    parser.add_argument('--detailed', '-d', type=str, default=None,
                        help='Show detailed analysis for specific symbol')
    parser.add_argument('--demo', action='store_true',
                        help='Run with simulated demo data (for testing)')
    parser.add_argument('--symbols', type=str, default=None,
                        help='Comma-separated list of specific symbols to scan')

    args = parser.parse_args()

    print_header()

    if args.legend:
        print_legend()
        return

    # Determine which symbols to scan
    if args.symbols:
        scan_universe = [s.strip().upper() for s in args.symbols.split(',')]
    else:
        scan_universe = STOCK_UNIVERSE

    # Demo mode uses generated data
    if args.demo:
        print("\n  [DEMO MODE] Using simulated data for testing")
        print("  Note: Results are illustrative only, not real market data")
        benchmark_data = generate_demo_data("SPY")
        print(f"  Demo benchmark data: {len(benchmark_data)} days generated")

        print(f"\n  Scanning {len(scan_universe)} stocks (demo)...")
        stock_scores = []

        for i, symbol in enumerate(scan_universe):
            if args.verbose:
                print(f"  [{i+1}/{len(scan_universe)}] Analyzing {symbol}...")

            score = score_stock_demo(symbol, benchmark_data, verbose=args.verbose)
            if score:
                stock_scores.append(score)
    else:
        # Fetch real benchmark data (S&P 500)
        print("\n  Fetching benchmark data (SPY)...")
        try:
            spy = yf.Ticker("SPY")
            benchmark_data = spy.history(period="1y")

            if len(benchmark_data) < 200:
                print("  Error: Could not fetch sufficient benchmark data")
                print("  Try running with --demo flag to test with simulated data")
                return
        except Exception as e:
            print(f"  Error fetching data: {str(e)[:80]}")
            print("\n  Tip: If you're behind a firewall or proxy, try:")
            print("    1. Run with --demo flag to test with simulated data")
            print("    2. Check your network connection")
            print("    3. Try again later if Yahoo Finance is down")
            return

        print(f"  Benchmark data: {len(benchmark_data)} days loaded")

        # Score all stocks
        print(f"\n  Scanning {len(scan_universe)} stocks...")
        stock_scores = []

        for i, symbol in enumerate(scan_universe):
            if args.verbose:
                print(f"  [{i+1}/{len(scan_universe)}] Analyzing {symbol}...")

            try:
                score = score_stock(symbol, benchmark_data, verbose=args.verbose)
                if score:
                    stock_scores.append(score)
            except Exception as e:
                if args.verbose:
                    print(f"  {symbol}: Error - {str(e)[:50]}")

    print(f"  Successfully analyzed {len(stock_scores)} stocks")

    # Sort by total score
    stock_scores.sort(key=lambda x: x.total_score, reverse=True)

    # Display top stocks
    top_stocks = stock_scores[:args.top]
    print_stock_table(top_stocks, f"TOP {args.top} MOMENTUM CANDIDATES")

    # Show detailed analysis for top 3 or specific symbol
    if args.detailed:
        detailed_stock = next((s for s in stock_scores if s.symbol == args.detailed.upper()), None)
        if detailed_stock:
            print_detailed_analysis(detailed_stock)
        else:
            print(f"\n  Symbol {args.detailed.upper()} not found in scan results")
    elif args.verbose:
        print("\n" + "=" * 90)
        print("  DETAILED ANALYSIS - TOP 3")
        print("=" * 90)
        for stock in top_stocks[:3]:
            print_detailed_analysis(stock)

    # Sector analysis
    if args.sectors:
        print(f"\n  Scanning {len(SECTOR_ETFS)} sector ETFs...")
        sector_scores = []

        for symbol, sector_name in SECTOR_ETFS.items():
            if args.demo:
                score = score_stock_demo(symbol, benchmark_data, verbose=False)
                if score:
                    score.name = sector_name
            else:
                score = score_sector_etf(symbol, sector_name, benchmark_data)
            if score:
                sector_scores.append(score)

        sector_scores.sort(key=lambda x: x.total_score, reverse=True)
        print_stock_table(sector_scores[:10], "TOP 10 SECTOR/THEMATIC ETFs")

    # Summary
    print("\n" + "=" * 90)
    print("  SUMMARY")
    print("=" * 90)

    # Count stocks with strong signals
    strong_candidates = [s for s in stock_scores if s.total_score >= 70]
    pivot_ready = [s for s in stock_scores if s.near_pivot and s.total_score >= 60]
    rs_leaders = [s for s in stock_scores if s.rs_new_high]

    print(f"\n  Strong Candidates (Score >= 70): {len(strong_candidates)}")
    print(f"  Near Pivot Point (Score >= 60):  {len(pivot_ready)}")
    print(f"  RS New Highs:                    {len(rs_leaders)}")

    if strong_candidates:
        print(f"\n  High-Priority Watch List:")
        for s in strong_candidates[:5]:
            signals = ", ".join(s.signals[:2]) if s.signals else ""
            print(f"    {s.symbol}: Score {s.total_score:.0f}, RS {s.rs_rating:.0f} - {signals}")

    print("\n" + "=" * 90)
    print("  Run daily before market open for best results.")
    print("  Use --verbose for detailed analysis, --legend for methodology.")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
