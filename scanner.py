"""
Core analysis engine — multi-symbol, 0DTE focused.
Returns a JSON-serializable dict for the Flask API.

Strategy parameters are read from scanner_config.json at startup.
Run optimizer.py to auto-tune those parameters against historical data.
"""
import os
import json
import requests
from datetime import datetime, time as dtime, timedelta
import pytz
from dotenv import load_dotenv

load_dotenv()


def _load_strategy_config():
    """Load strategy parameters from scanner_config.json. Falls back to safe defaults."""
    defaults = {
        "ema_pts":               2,
        "vwap_pos_pts":          2,
        "vwap_bounce_pts":       2,
        "vwap_bounce_atr":       0.35,
        "orb_fresh_pts":         2,
        "orb_fresh_atr":         1.0,
        "orb_ext_pts":           1,
        "ob_zone_pts":           2,
        "ob_near_pts":           1,
        "allow_afternoon":       True,
        "require_specific_setup": False,
    }
    try:
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scanner_config.json")
        with open(cfg_path) as f:
            loaded = json.load(f)
        # Only merge non-comment keys
        defaults.update({k: v for k, v in loaded.items() if not k.startswith("_")})
    except Exception:
        pass
    return defaults

# Loaded once at import time — optimizer.py writes the file, Flask restarts pick it up
SCFG = _load_strategy_config()

API_KEY    = os.environ["ALPACA_API_KEY"]
SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]
BASE_URL   = "https://data.alpaca.markets"
HEADERS    = {"APCA-API-KEY-ID": API_KEY, "APCA-API-SECRET-KEY": SECRET_KEY}
ET         = pytz.timezone("America/New_York")


# ── Market / time helpers ─────────────────────────────────────────────────

def is_market_open():
    now = datetime.now(ET)
    return now.weekday() < 5 and dtime(9, 30) <= now.time() <= dtime(16, 0)

def get_time_window():
    """
    Returns (status, message, is_safe_to_trade).
    Drives the "AVOID / CAUTION / PRIME" banner in the dashboard.
    """
    t = datetime.now(ET).time()
    if not is_market_open():
        return "CLOSED", "Market closed", False
    if dtime(9, 30) <= t < dtime(9, 45):
        return (
            "AVOID_OPEN",
            "Opening 15 min — contracts expensive, spread wide, volatility extreme. AVOID.",
            False,
        )
    if dtime(9, 45) <= t < dtime(11, 30):
        return "PRIME", "Prime window (9:45–11:30) — best directional setups of the day.", True
    if dtime(11, 30) <= t < dtime(13, 0):
        return (
            "LUNCH_CHOP",
            "Lunch hour (11:30–1:00) — volume thins, price chops. Reduce size or wait.",
            False,
        )
    if dtime(13, 0) <= t < dtime(15, 30):
        return "AFTERNOON", "Afternoon session (1:00–3:30) — directional moves resume.", True
    return (
        "EOD_GAMMA",
        "Last 30 min — 0DTE gamma spikes, theta burns fast. Manage open trades only.",
        False,
    )


# ── Data fetching ─────────────────────────────────────────────────────────

def _fetch_bars_raw(symbol, timeframe, limit, start_iso, feed=None):
    """Single bars request — returns list of bar dicts (oldest→newest)."""
    params = {
        "timeframe": timeframe,
        "limit":     limit,
        "start":     start_iso,
        "sort":      "desc",   # newest first so limit window anchors to NOW
    }
    if feed:
        params["feed"] = feed
    r = requests.get(
        f"{BASE_URL}/v2/stocks/{symbol}/bars",
        headers=HEADERS,
        params=params,
        timeout=10,
    )
    r.raise_for_status()
    bars = r.json().get("bars", [])
    bars.reverse()   # flip to oldest→newest for indicator math
    return bars


def get_bars(symbol, timeframe="5Min"):
    """Fetch the most recent bars with escalating fallbacks.

    Tries multiple (feed, days_back) combinations until we have enough bars.
    This handles:
      - NASDAQ stocks (NFLX, NVDA, AAPL) that route little flow through IEX
      - Monday mornings after long weekends / holidays (0 trading days in 2 days)
      - Any symbol where a particular feed has sparse data
    """
    LIMIT = {
        "1Min":  500, "3Min": 400, "5Min": 300,
        "15Min": 200, "1Hour": 100,
    }.get(timeframe, 300)

    MIN_BARS = 30   # need at least this many for EMA21 + indicators

    def start_iso(days_back):
        dt = datetime.now(ET) - timedelta(days=days_back)
        dt = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        return dt.isoformat()

    # Escalating attempts: (feed, calendar_days_back)
    # Wider lookback on each retry ensures we survive holidays, long weekends,
    # and stocks with sparse data on a given feed.
    attempts = [
        ("iex",  5),    # IEX, covers Mon after 3-day weekend
        (None,   5),    # consolidated / SIP, same window
        (None,  10),    # consolidated, wider — covers holiday weeks
        (None,  20),    # last resort — very wide window
    ]

    best = []
    for feed, days_back in attempts:
        try:
            bars = _fetch_bars_raw(symbol, timeframe, LIMIT, start_iso(days_back), feed=feed)
        except Exception:
            continue
        if len(bars) > len(best):
            best = bars
        if len(best) >= MIN_BARS:
            return best   # good enough — stop retrying

    return best   # caller checks length; may still be < MIN_BARS at market open


def get_latest_price(symbol):
    """Fetch the most recent trade price — much fresher than the last bar close.
    Tries IEX first; falls back to no-feed (consolidated) if IEX has no trade."""
    for feed in ("iex", None):
        try:
            params = {"feed": feed} if feed else {}
            r = requests.get(
                f"{BASE_URL}/v2/stocks/{symbol}/trades/latest",
                headers=HEADERS,
                params=params,
                timeout=5,
            )
            r.raise_for_status()
            price = r.json().get("trade", {}).get("p")
            if price:
                return price
        except Exception:
            pass
    return None

def get_prev_day_bar(symbol):
    r = requests.get(
        f"{BASE_URL}/v2/stocks/{symbol}/bars",
        headers=HEADERS,
        params={"timeframe": "1Day", "limit": 5, "feed": "iex"},
        timeout=10,
    )
    r.raise_for_status()
    bars = r.json().get("bars", [])
    today = datetime.now(ET).date()
    for bar in reversed(bars):
        d = datetime.fromisoformat(bar["t"].replace("Z", "+00:00")).astimezone(ET).date()
        if d < today:
            return bar
    return bars[-2] if len(bars) >= 2 else None


# ── Indicators ────────────────────────────────────────────────────────────

def ema(values, period):
    k = 2 / (period + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1 - k))
    return out

def rsi_single(closes, period=14):
    if len(closes) < period + 1:
        return 50.0
    gains  = [max(closes[i] - closes[i-1], 0) for i in range(1, len(closes))]
    losses = [max(closes[i-1] - closes[i], 0) for i in range(1, len(closes))]
    ag = sum(gains[-period:])  / period
    al = sum(losses[-period:]) / period
    return 100.0 if al == 0 else 100 - (100 / (1 + ag / al))

def rsi_series(closes, period=14):
    return [rsi_single(closes[:i+1], period) for i in range(len(closes))]

def macd_calc(closes, fast=12, slow=26, signal=9):
    if len(closes) < slow + signal:
        return 0.0, 0.0, 0.0
    ef = ema(closes, fast)
    es = ema(closes, slow)
    ml = [f - s for f, s in zip(ef, es)]
    sl = ema(ml, signal)
    hist = [m - s for m, s in zip(ml, sl)]
    return ml[-1], sl[-1], hist[-1]

def bollinger(closes, period=20, k=2):
    if len(closes) < period:
        p = closes[-1]
        return p, p, p
    recent = closes[-period:]
    mid = sum(recent) / period
    sd = (sum((c - mid) ** 2 for c in recent) / period) ** 0.5
    return mid + k * sd, mid, mid - k * sd

def atr_calc(bars, period=14):
    if len(bars) < 2:
        return 0.0
    trs = [
        max(bars[i]["h"] - bars[i]["l"],
            abs(bars[i]["h"] - bars[i-1]["c"]),
            abs(bars[i]["l"] - bars[i-1]["c"]))
        for i in range(1, len(bars))
    ]
    return sum(trs[-period:]) / min(len(trs), period)

def running_vwap(bars):
    """Day-cumulative VWAP — resets when date changes."""
    out = []
    cum_tp_vol = 0.0
    cum_vol    = 0.0
    prev_date  = None
    for b in bars:
        d = datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(ET).date()
        if d != prev_date:
            cum_tp_vol = 0.0
            cum_vol    = 0.0
            prev_date  = d
        tp = (b["h"] + b["l"] + b["c"]) / 3
        cum_tp_vol += tp * b["v"]
        cum_vol    += b["v"]
        out.append(cum_tp_vol / cum_vol if cum_vol else 0.0)
    return out

def ema_slope(vals, lookback=3):
    """% change of EMA over last `lookback` bars."""
    if len(vals) < lookback + 1:
        return 0.0
    return (vals[-1] - vals[-lookback]) / vals[-lookback] * 100


# ── Chop detection ────────────────────────────────────────────────────────

def detect_chop(bars, closes, e9_vals, e21_vals, rsi_vals):
    """
    Three conditions checked. Two or more firing = choppy.
    Returns (is_choppy: bool, message: str)
    """
    if len(closes) < 20:
        return False, "Insufficient data"

    atr   = atr_calc(bars)
    trs_recent = [
        max(bars[i]["h"] - bars[i]["l"],
            abs(bars[i]["h"] - bars[i-1]["c"]),
            abs(bars[i]["l"] - bars[i-1]["c"]))
        for i in range(max(1, len(bars)-21), len(bars))
    ]
    avg_atr = sum(trs_recent) / len(trs_recent) if trs_recent else atr

    ema_spread_pct = abs(e9_vals[-1] - e21_vals[-1]) / closes[-1] * 100
    rsi_range      = max(rsi_vals[-5:]) - min(rsi_vals[-5:]) if len(rsi_vals) >= 5 else 20

    low_atr    = atr < avg_atr * 0.75
    flat_emas  = ema_spread_pct < 0.08
    tight_rsi  = rsi_range < 8

    flags = sum([low_atr, flat_emas, tight_rsi])

    if flags >= 2:
        parts = []
        if low_atr:   parts.append(f"ATR {atr:.2f} < 75% of avg {avg_atr:.2f}")
        if flat_emas: parts.append(f"EMA spread {ema_spread_pct:.3f}% (flat)")
        if tight_rsi: parts.append(f"RSI range only {rsi_range:.1f} pts")
        return True, "CHOP: " + " | ".join(parts)

    return False, f"Trending — ATR {atr:.2f}, EMA spread {ema_spread_pct:.2f}%"


# ── Structure ─────────────────────────────────────────────────────────────

def detect_order_blocks(bars):
    price = bars[-1]["c"]
    bull_obs, bear_obs = [], []
    for i in range(len(bars) - 4):
        c   = bars[i]
        nxt = bars[i+1:i+4]
        if c["c"] < c["o"]:
            if all(n["c"] > n["o"] for n in nxt) and nxt[-1]["c"] > c["o"]:
                bull_obs.append({"hi": c["o"], "lo": c["c"], "bar_idx": i})
        if c["c"] > c["o"]:
            if all(n["c"] < n["o"] for n in nxt) and nxt[-1]["c"] < c["o"]:
                bear_obs.append({"hi": c["c"], "lo": c["o"], "bar_idx": i})
    active_bull = sorted([ob for ob in bull_obs if ob["hi"] < price + (price * 0.002)],
                         key=lambda x: price - x["hi"])
    active_bear = sorted([ob for ob in bear_obs if ob["lo"] > price - (price * 0.002)],
                         key=lambda x: x["lo"] - price)
    return active_bull[:3], active_bear[:3]


def get_opening_range(bars):
    """
    Returns (orh, orl) — the 9:30–9:44 high and low (opening range).
    Returns (None, None) if today's opening bars aren't in the dataset.
    """
    today = datetime.now(ET).date()
    or_bars = []
    for b in bars:
        dt = datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(ET)
        if dt.date() == today and dtime(9, 30) <= dt.time() < dtime(9, 45):
            or_bars.append(b)
    if not or_bars:
        return None, None
    return max(b["h"] for b in or_bars), min(b["l"] for b in or_bars)

def pivot_points(prev):
    if not prev:
        return {}
    h, l, c = prev["h"], prev["l"], prev["c"]
    p = (h + l + c) / 3
    return {
        "R3": round(h + 2 * (p - l), 2),
        "R2": round(p + (h - l), 2),
        "R1": round(2 * p - l, 2),
        "PP": round(p, 2),
        "S1": round(2 * p - h, 2),
        "S2": round(p - (h - l), 2),
        "S3": round(l - 2 * (h - p), 2),
    }

def swing_levels(bars, wing=3):
    highs, lows = [], []
    for i in range(wing, len(bars) - wing):
        if all(bars[i]["h"] >= bars[j]["h"] for j in range(i - wing, i + wing + 1) if j != i):
            highs.append(bars[i]["h"])
        if all(bars[i]["l"] <= bars[j]["l"] for j in range(i - wing, i + wing + 1) if j != i):
            lows.append(bars[i]["l"])
    return highs[-4:], lows[-4:]

def candle_pattern(bars):
    if len(bars) < 2:
        return "neutral", "No pattern data"
    c, p = bars[-1], bars[-2]
    body  = abs(c["c"] - c["o"])
    total = c["h"] - c["l"]
    if total > 0 and body / total < 0.15:
        return "neutral", "Doji — indecision, wait for next candle to confirm"
    if (c["c"] > c["o"] and p["c"] < p["o"]
            and c["o"] <= p["c"] and c["c"] >= p["o"]):
        return "bull", "Bullish engulfing — strong reversal signal"
    if (c["c"] < c["o"] and p["c"] > p["o"]
            and c["o"] >= p["c"] and c["c"] <= p["o"]):
        return "bear", "Bearish engulfing — strong reversal signal"
    if total > 0 and body / total > 0.70:
        tag = "bull" if c["c"] > c["o"] else "bear"
        return tag, f"Strong {'bull' if tag == 'bull' else 'bear'} candle ({body/total*100:.0f}% body)"
    return "neutral", "Normal candle — no pattern edge"


# ── Position sizing ───────────────────────────────────────────────────────

def position_size(score, is_choppy, time_status):
    """
    Returns (label, reason, pct) for 0DTE sizing.
    pct is 0–100 representing % of normal max size.
    """
    if is_choppy:
        return "STAY OUT", "Choppy market — no directional edge.", 0
    if time_status == "AVOID_OPEN":
        return "STAY OUT", "Opening 15 min — wait for structure to form.", 0
    if time_status == "LUNCH_CHOP":
        return "REDUCE", "Lunch hour — cut size to 25% max if trading.", 25
    if time_status == "EOD_GAMMA":
        return "REDUCE", "Last 30 min — 0DTE gamma risk; manage existing trades only.", 25

    abs_s = abs(score)
    if abs_s <= 1:
        return "STAY OUT", "Score too low for 0DTE edge — wait for cleaner setup.", 0
    if abs_s == 2:
        return "SMALL",    "Weak setup — 25% size, tight stop mentally.", 25
    if abs_s == 3:
        return "MODERATE", "Decent setup — 50% size.", 50
    if abs_s == 4:
        return "FULL",     "Strong setup — 75% size.", 75
    return "MAX", "Very high conviction — full size. Execute.", 100


# ── Main analysis ─────────────────────────────────────────────────────────

def analyze(symbol="SPY", timeframe="5Min"):
    bars     = get_bars(symbol, timeframe=timeframe)
    prev_bar = get_prev_day_bar(symbol)

    # Only bail if there is truly nothing to show — even 1 bar is displayable.
    # We never block on bar count; indicators degrade gracefully when bars are few.
    if len(bars) == 0:
        return {
            "error":       f"No bar data returned for {symbol}. Check the symbol or try again.",
            "market_open": is_market_open(),
            "timestamp":   datetime.now(ET).strftime("%I:%M:%S %p ET"),
        }

    # Warn (but don't block) when history is thin — indicators will be approximate
    limited_data = len(bars) < 26

    closes  = [b["c"] for b in bars]
    volumes = [b["v"] for b in bars]

    e9_vals   = ema(closes, 9)
    e21_vals  = ema(closes, 21)
    rsi_vals  = rsi_series(closes)
    vwap_vals = running_vwap(bars)

    # Use the freshest available price — latest trade is more current than bar close
    latest_px = get_latest_price(symbol)
    price     = latest_px if latest_px else closes[-1]
    e9        = e9_vals[-1]
    e21       = e21_vals[-1]
    rsi_v     = rsi_vals[-1]
    vwap_v    = vwap_vals[-1]
    avg_vol   = sum(volumes[:-1]) / max(len(volumes) - 1, 1)
    vol_ratio = volumes[-1] / avg_vol if avg_vol else 1.0
    mv, ms, mh = macd_calc(closes)
    bu, bm, bl  = bollinger(closes)
    atr_v       = atr_calc(bars)
    e9_slp      = ema_slope(e9_vals)

    is_choppy, chop_msg = detect_chop(bars, closes, e9_vals, e21_vals, rsi_vals)
    bull_obs, bear_obs  = detect_order_blocks(bars)
    orh, orl            = get_opening_range(bars)
    pivots              = pivot_points(prev_bar)
    sh, sl              = swing_levels(bars)
    candle_tag, candle_msg = candle_pattern(bars)
    time_status, time_msg, time_safe = get_time_window()

    score      = 0
    reasons    = []
    setup_type = "TREND CONTINUATION"   # overwritten below when a specific setup fires

    def add(tag, text, pts=0):
        nonlocal score
        score += pts
        reasons.append({"tag": tag, "text": text, "pts": pts})

    # ═══════════════════════════════════════════════════════════════════════
    # PROVEN 0DTE STRATEGY — 3-layer confluence model
    #
    # LAYER 1 — Directional Bias (±2 pts each):
    #   EMA9 vs EMA21 (trend structure)
    #   VWAP position (intraday buyer/seller control)
    #   Both MUST agree → core_aligned; if split, confidence capped.
    #
    # LAYER 2 — Setup Detection (±2 pts when fired):
    #   ORB  : Opening Range Breakout — price clears 9:30-9:44 H or L
    #   VWAP Bounce : price retests VWAP in the trend direction
    #   Order Blocks: price AT a demand (bull OB) or supply (bear OB) zone
    #   These are the ENTRY TRIGGERS — high-probability specific setups.
    #
    # LAYER 3 — Confirmation (±1 pt each):
    #   EMA slope, RSI, MACD, Bollinger, swing structure, volume, candle
    #
    # SIGNAL fires at score ≥ 3 / ≤ -3.
    # ENTER NOW requires score ≥ 6, core_aligned, MTF confirm (client-side).
    # ═══════════════════════════════════════════════════════════════════════

    # Pull live strategy params (set by optimizer.py, read from scanner_config.json)
    _ema_pts      = SCFG["ema_pts"]
    _vwap_pos_pts = SCFG["vwap_pos_pts"]
    _vwap_b_pts   = SCFG["vwap_bounce_pts"]
    _vwap_b_atr   = SCFG["vwap_bounce_atr"]
    _orb_f_pts    = SCFG["orb_fresh_pts"]
    _orb_f_atr    = SCFG["orb_fresh_atr"]
    _orb_ext_pts  = SCFG["orb_ext_pts"]
    _ob_zone_pts  = SCFG["ob_zone_pts"]
    _ob_near_pts  = SCFG["ob_near_pts"]

    # ── LAYER 1a: EMA trend — primary direction filter
    ema_bull = e9 > e21
    if ema_bull:
        add("bull", f"EMA9 {e9:.2f} > EMA21 {e21:.2f} — uptrend structure", +_ema_pts)
    else:
        add("bear", f"EMA9 {e9:.2f} < EMA21 {e21:.2f} — downtrend structure", -_ema_pts)

    # ── LAYER 1b: VWAP position — intraday directional anchor
    vwap_dist = (price - vwap_v) / vwap_v * 100
    vwap_bull = price > vwap_v
    if vwap_bull:
        add("bull", f"Above VWAP ${vwap_v:.2f} (+{vwap_dist:.2f}%) — buyers in control", +_vwap_pos_pts)
    else:
        add("bear", f"Below VWAP ${vwap_v:.2f} ({vwap_dist:.2f}%) — sellers in control", -_vwap_pos_pts)

    # Core alignment — EMA and VWAP must agree
    core_aligned = (ema_bull == vwap_bull)
    if not core_aligned:
        add("neutral", "⚠ EMA and VWAP disagree — conflicting signals, reduce conviction")

    # ── LAYER 2: Setup Detection — specific high-probability entry triggers

    # ── 2a: Opening Range Breakout / Breakdown (±2 pts)
    # The opening range (9:30–9:44) high/low acts as a bias anchor all day.
    # Breaking above ORH = institutional buyers stepped in. Below ORL = sellers.
    if orh is not None and orl is not None:
        orb_range = orh - orl
        if price > orh:
            ext_mult = (price - orh) / atr_v if atr_v else 0
            if ext_mult < _orb_f_atr:
                setup_type = "ORB BREAKOUT"
                add("bull",
                    f"★ ORB Breakout — above opening range high ${orh:.2f} "
                    f"(+{ext_mult:.2f}x ATR above, fresh breakout)", +_orb_f_pts)
            elif ext_mult < 2.5:
                add("bull",
                    f"ORB extended breakout ({ext_mult:.1f}x ATR above ORH ${orh:.2f}) — "
                    f"directional but entering late, reduce size", +_orb_ext_pts)
            else:
                add("neutral",
                    f"ORB move exhausted — {ext_mult:.1f}x ATR above ORH. Do not chase.")
        elif price < orl:
            ext_mult = (orl - price) / atr_v if atr_v else 0
            if ext_mult < _orb_f_atr:
                setup_type = "ORB BREAKDOWN"
                add("bear",
                    f"★ ORB Breakdown — below opening range low ${orl:.2f} "
                    f"(−{ext_mult:.2f}x ATR below, fresh breakdown)", -_orb_f_pts)
            elif ext_mult < 2.5:
                add("bear",
                    f"ORB extended breakdown ({ext_mult:.1f}x ATR below ORL ${orl:.2f}) — "
                    f"directional but entering late, reduce size", -_orb_ext_pts)
            else:
                add("neutral",
                    f"ORB move exhausted — {ext_mult:.1f}x ATR below ORL. Do not chase.")
        else:
            inside_pct = (price - orl) / orb_range * 100 if orb_range else 50
            add("neutral",
                f"Inside opening range ${orl:.2f}–${orh:.2f} ({inside_pct:.0f}% of range) — "
                f"wait for breakout/breakdown before entering")

    # ── 2b: VWAP Bounce setup (±2 pts)
    # Price returning to VWAP in the direction of the trend = textbook 0DTE entry.
    # Condition: within 0.35 ATR of VWAP + EMA and VWAP agree
    vwap_dist_atr = abs(price - vwap_v) / atr_v if atr_v else 99
    if vwap_dist_atr <= _vwap_b_atr and core_aligned:
        if ema_bull and vwap_bull:
            setup_type = "VWAP BOUNCE"
            add("bull",
                f"★ VWAP Bounce Long — price retesting VWAP ${vwap_v:.2f} in uptrend "
                f"({vwap_dist_atr:.2f}x ATR away). High-prob entry.", +_vwap_b_pts)
        elif not ema_bull and not vwap_bull:
            setup_type = "VWAP BOUNCE"
            add("bear",
                f"★ VWAP Bounce Short — price retesting VWAP ${vwap_v:.2f} in downtrend "
                f"({vwap_dist_atr:.2f}x ATR away). High-prob entry.", -_vwap_b_pts)

    # ── 2c: Order Block Scoring — demand/supply zones (±2 when AT zone, ±1 nearby)
    # Order blocks are the last candle before a strong impulsive move.
    # Bullish OB = last bearish candle before a bullish impulse (demand zone).
    # Bearish OB = last bullish candle before a bearish impulse (supply zone).
    ob_in_zone = False
    for ob in bull_obs[:2]:
        in_zone    = ob["lo"] <= price <= ob["hi"] + atr_v * 0.15
        just_above = 0 < (price - ob["hi"]) <= atr_v * 0.3
        if in_zone:
            add("bull",
                f"★ In Bullish OB ${ob['lo']:.2f}–${ob['hi']:.2f} — demand zone, "
                f"strong institutional support here", +_ob_zone_pts)
            ob_in_zone = True
            break
        elif just_above:
            add("bull",
                f"Just above Bullish OB ${ob['lo']:.2f}–${ob['hi']:.2f} — demand zone holding "
                f"({price - ob['hi']:.2f} clear)", +_ob_near_pts)
            break
        else:
            dist = price - ob["hi"]
            add("bull",
                f"Bullish OB ${ob['lo']:.2f}–${ob['hi']:.2f} — support {dist:.2f} pts below")

    for ob in bear_obs[:2]:
        in_zone    = ob["lo"] - atr_v * 0.15 <= price <= ob["hi"]
        just_below = 0 < (ob["lo"] - price) <= atr_v * 0.3
        if in_zone:
            add("bear",
                f"★ In Bearish OB ${ob['lo']:.2f}–${ob['hi']:.2f} — supply zone, "
                f"institutional sellers expected here", -_ob_zone_pts)
            ob_in_zone = True
            break
        elif just_below:
            add("bear",
                f"Just below Bearish OB ${ob['lo']:.2f}–${ob['hi']:.2f} — supply zone capping "
                f"({ob['lo'] - price:.2f} pts overhead)", -_ob_near_pts)
            break
        else:
            dist = ob["lo"] - price
            add("bear",
                f"Bearish OB ${ob['lo']:.2f}–${ob['hi']:.2f} — resistance {dist:.2f} pts above")

    # ── LAYER 3: Confirmation signals (±1 pt each)

    # EMA slope — is the trend accelerating or stalling?
    if e9_slp > 0.06:
        add("bull", f"EMA9 accelerating up ({e9_slp:+.3f}%) — momentum building", +1)
    elif e9_slp < -0.06:
        add("bear", f"EMA9 accelerating down ({e9_slp:+.3f}%) — momentum dropping", -1)
    else:
        add("neutral", f"EMA9 slope flat ({e9_slp:+.3f}%) — no acceleration yet")

    # RSI momentum
    if rsi_v >= 60:
        add("bull", f"RSI {rsi_v:.1f} — bullish momentum", +1)
    elif rsi_v <= 40:
        add("bear", f"RSI {rsi_v:.1f} — bearish momentum", -1)
    else:
        add("neutral", f"RSI {rsi_v:.1f} — neutral zone, no clear momentum")

    # RSI extremes (reversal warning)
    if rsi_v > 78:
        add("bear", f"RSI overbought ({rsi_v:.1f}) — extended, fade risk on calls", -1)
    elif rsi_v < 22:
        add("bull", f"RSI oversold ({rsi_v:.1f}) — extended, bounce risk on puts", +1)

    # MACD
    if mh > 0.001 and mv > ms:
        add("bull", f"MACD bullish ({mv:.3f} > {ms:.3f}, hist {mh:+.4f})", +1)
    elif mh < -0.001 and mv < ms:
        add("bear", f"MACD bearish ({mv:.3f} < {ms:.3f}, hist {mh:+.4f})", -1)
    else:
        add("neutral", f"MACD near crossover (hist {mh:+.4f}) — wait for separation")

    # Bollinger Bands position
    bb_pct = (price - bl) / (bu - bl) * 100 if bu != bl else 50
    if price > bu:
        add("bear", f"Price above BB upper ${bu:.2f} — extended, reversal risk", -1)
    elif price < bl:
        add("bull", f"Price below BB lower ${bl:.2f} — compressed, bounce zone", +1)
    elif bb_pct > 65:
        add("bull", f"BB position {bb_pct:.0f}% — upper half, bullish", +1)
    elif bb_pct < 35:
        add("bear", f"BB position {bb_pct:.0f}% — lower half, bearish", -1)
    else:
        add("neutral", f"BB position {bb_pct:.0f}% — mid-range, no edge")

    # Swing structure — higher highs/lows vs lower lows/highs (last 12 bars)
    if len(bars) >= 12:
        recent = bars[-12:]
        highs  = [b["h"] for b in recent]
        lows   = [b["l"] for b in recent]
        mid    = len(highs) // 2
        hh = highs[-1] > max(highs[:mid])
        hl = lows[-1]  > min(lows[:mid])
        lh = highs[-1] < max(highs[:mid])
        ll = lows[-1]  < min(lows[:mid])
        if hh and hl:
            add("bull", "Bullish structure — HH + HL (last 12 bars)", +1)
        elif ll and lh:
            add("bear", "Bearish structure — LL + LH (last 12 bars)", -1)
        elif hh or hl:
            add("bull", "Partial bull structure — watching for follow-through", 0)
        elif ll or lh:
            add("bear", "Partial bear structure — watching for breakdown", 0)
        else:
            add("neutral", "No clear swing structure — consolidating")

    # Volume conviction (2x required for a scored point)
    if vol_ratio >= 2.0:
        pts = +1 if score > 0 else -1
        add("bull" if pts > 0 else "bear",
            f"Volume {vol_ratio:.1f}x avg — strong conviction behind move", pts)
    elif vol_ratio >= 1.5:
        add("neutral", f"Volume {vol_ratio:.1f}x avg — moderate, watch for increase")
    elif vol_ratio < 0.7:
        add("neutral", f"Volume {vol_ratio:.1f}x avg — thin market, move lacks commitment")
    else:
        add("neutral", f"Volume {vol_ratio:.1f}x avg — normal")

    # Candle pattern
    cpat_pts = +1 if candle_tag == "bull" else (-1 if candle_tag == "bear" else 0)
    add(candle_tag, candle_msg, cpat_pts)

    # ── Nearby pivot levels (informational — no score)
    if pivots:
        for name, val in pivots.items():
            if abs(val - price) < atr_v * 1.5:
                tag = "bull" if val <= price else "bear"
                add(tag, f"Near pivot {name} @ ${val:.2f} (Δ{price - val:+.2f})")

    # ── ATR targets (always shown, no score)
    add("neutral",
        f"ATR {atr_v:.2f} | T1 ${price + atr_v * 0.5:.2f} / T2 ${price + atr_v:.2f} / T3 ${price + atr_v * 2:.2f}")

    # ── Derive final signal
    if is_choppy:
        signal = "WAIT"
    elif score >= 3:
        signal = "CALLS"
    elif score <= -3:
        signal = "PUTS"
    else:
        signal = "WAIT"

    # Config-driven filters (set by optimizer.py based on backtest results)
    if not SCFG.get("allow_afternoon", True) and time_status == "AFTERNOON":
        signal = "WAIT"   # afternoon trades have negative expectancy per backtest
    if SCFG.get("require_specific_setup", False) and setup_type == "TREND CONTINUATION":
        signal = "WAIT"   # generic trend continuation has no edge per backtest

    # Confidence: cap at LOW if core not aligned (EMA vs VWAP split)
    abs_score = abs(score)
    if not core_aligned:
        confidence = "LOW" if abs_score >= 4 else "WEAK"
    else:
        confidence = (
            "VERY HIGH" if abs_score >= 9 else
            "HIGH"      if abs_score >= 7 else
            "MODERATE"  if abs_score >= 5 else
            "LOW"       if abs_score >= 3 else
            "WEAK"
        )

    size_label, size_reason, size_pct = position_size(score, is_choppy, time_status)

    # ── Chart data — send ALL bars so the user can scroll back through history
    n    = len(bars)
    disp = bars
    e9_d  = e9_vals
    e21_d = e21_vals
    rsi_d = rsi_vals
    vwap_d = vwap_vals

    chart_candles = []
    chart_volume  = []
    chart_e9      = []
    chart_e21     = []
    chart_rsi     = []
    chart_vwap    = []

    for i, b in enumerate(disp):
        ts = int(datetime.fromisoformat(b["t"].replace("Z", "+00:00")).timestamp())
        chart_candles.append({"time": ts, "open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"]})
        chart_volume.append({
            "time": ts, "value": b["v"],
            "color": "#26a69a" if b["c"] >= b["o"] else "#ef5350",
        })
        chart_e9.append({"time":  ts, "value": round(e9_d[i],   2)})
        chart_e21.append({"time": ts, "value": round(e21_d[i],  2)})
        chart_rsi.append({"time": ts, "value": round(rsi_d[i],  1)})
        chart_vwap.append({"time": ts, "value": round(vwap_d[i], 2)})

    # ── Prev day levels
    prev_levels = {}
    if prev_bar:
        prev_levels = {
            "high":  prev_bar["h"],
            "low":   prev_bar["l"],
            "close": prev_bar["c"],
            "date":  datetime.fromisoformat(prev_bar["t"].replace("Z", "+00:00"))
                             .astimezone(ET).strftime("%b %d"),
        }

    return {
        "symbol":      symbol,
        "timeframe":   timeframe,
        "price":       round(price, 2),
        "signal":      signal,
        "score":       score,
        "confidence":  confidence,
        "setup_type":  setup_type,
        "is_choppy":   is_choppy,
        "chop_msg":    chop_msg,
        "time_status": time_status,
        "time_msg":    time_msg,
        "time_safe":   time_safe,
        "position_size":  size_label,
        "size_pct":       size_pct,
        "size_reason":    size_reason,
        "indicators": {
            "e9":           round(e9, 2),
            "e21":          round(e21, 2),
            "e9_slope":     round(e9_slp, 3),
            "rsi":          round(rsi_v, 1),
            "vwap":         round(vwap_v, 2),
            "macd":         round(mv, 4),
            "macd_signal":  round(ms, 4),
            "macd_hist":    round(mh, 4),
            "bb_upper":     round(bu, 2),
            "bb_mid":       round(bm, 2),
            "bb_lower":     round(bl, 2),
            "atr":          round(atr_v, 2),
            "vol_ratio":    round(vol_ratio, 2),
        },
        "key_levels": {
            "pivots":      pivots,
            "swing_highs": sh,
            "swing_lows":  sl,
            "prev_day":    prev_levels,
            "orh":         round(orh, 2) if orh is not None else None,
            "orl":         round(orl, 2) if orl is not None else None,
        },
        "order_blocks": {
            "bull": [{"hi": round(ob["hi"], 2), "lo": round(ob["lo"], 2)} for ob in bull_obs],
            "bear": [{"hi": round(ob["hi"], 2), "lo": round(ob["lo"], 2)} for ob in bear_obs],
        },
        "reasons": reasons,
        "core_aligned": core_aligned,
        "limited_data": limited_data,
        "bar_count":    len(bars),
        "chart": {
            "candles": chart_candles,
            "ema9":    chart_e9,
            "ema21":   chart_e21,
            "rsi":     chart_rsi,
            "volume":  chart_volume,
            "vwap":    chart_vwap,
        },
        "market_open": is_market_open(),
        "timestamp":   datetime.now(ET).strftime("%I:%M:%S %p ET"),
    }
