#!/usr/bin/env python3
"""
SPY Enhanced Signal Scanner
- Terminal candlestick chart with EMAs + RSI + Volume
- Order block detection (bullish & bearish)
- Key levels: pivots, swing highs/lows, VWAP, round numbers, prev day H/L
- Indicators: EMA, RSI, MACD, Bollinger Bands, ATR
- Full scoring with color-coded analysis
"""

import os, time
import requests
import warnings
warnings.filterwarnings("ignore")
import plotext as plt
from datetime import datetime, time as dtime
import pytz
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────
API_KEY    = os.environ["ALPACA_API_KEY"]
SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]

SYMBOL   = "SPY"
INTERVAL = 300   # seconds between checks
LOOKBACK = 100   # 5-min bars to fetch

BASE_URL = "https://data.alpaca.markets"
HEADERS  = {
    "APCA-API-KEY-ID":     API_KEY,
    "APCA-API-SECRET-KEY": SECRET_KEY,
}
ET           = pytz.timezone("America/New_York")
MARKET_OPEN  = dtime(9, 30)
MARKET_CLOSE = dtime(16, 0)

# ── Colors ────────────────────────────────────────────────────────────────
G   = "\033[92m"   # green
R   = "\033[91m"   # red
Y   = "\033[93m"   # yellow
C   = "\033[96m"   # cyan
M   = "\033[95m"   # magenta
W   = "\033[97m"   # white
DM  = "\033[2m"    # dim
B   = "\033[1m"    # bold
X   = "\033[0m"    # reset
BG_G = "\033[42m"  # green background
BG_R = "\033[41m"  # red background
BK   = "\033[30m"  # black text

ENTER_NOW_THRESHOLD = 4  # |score| must reach this for ENTER NOW

# ── Market ────────────────────────────────────────────────────────────────
def is_market_open():
    now = datetime.now(ET)
    return now.weekday() < 5 and MARKET_OPEN <= now.time() <= MARKET_CLOSE

# ── Data ──────────────────────────────────────────────────────────────────
def get_bars(timeframe="5Min", limit=LOOKBACK):
    url = f"{BASE_URL}/v2/stocks/{SYMBOL}/bars"
    r = requests.get(url, headers=HEADERS,
                     params={"timeframe": timeframe, "limit": limit, "feed": "iex"},
                     timeout=10)
    r.raise_for_status()
    return r.json().get("bars", [])

def get_prev_day_bar():
    url = f"{BASE_URL}/v2/stocks/{SYMBOL}/bars"
    r = requests.get(url, headers=HEADERS,
                     params={"timeframe": "1Day", "limit": 5, "feed": "iex"},
                     timeout=10)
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
    result = [values[0]]
    for v in values[1:]:
        result.append(v * k + result[-1] * (1 - k))
    return result

def rsi(closes, period=14):
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0))
        losses.append(max(-d, 0))
    ag = sum(gains[-period:]) / period
    al = sum(losses[-period:]) / period
    if al == 0:
        return 100.0
    return 100 - (100 / (1 + ag / al))

def rsi_series(closes, period=14):
    """Full RSI series for charting."""
    vals = []
    for i in range(len(closes)):
        vals.append(rsi(closes[:i+1], period))
    return vals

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
    trs = []
    for i in range(1, len(bars)):
        h, l, pc = bars[i]["h"], bars[i]["l"], bars[i-1]["c"]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    return sum(trs[-period:]) / min(len(trs), period)

def vwap_calc(bars):
    tp_vol = sum((b["h"] + b["l"] + b["c"]) / 3 * b["v"] for b in bars)
    vol    = sum(b["v"] for b in bars)
    return tp_vol / vol if vol else 0.0

# ── Order Blocks ──────────────────────────────────────────────────────────
def detect_order_blocks(bars):
    """
    Bullish OB  : last bearish candle before 3+ consecutive bullish candles.
    Bearish OB  : last bullish candle before 3+ consecutive bearish candles.
    Returns closest active (unmitigated) blocks near current price.
    """
    price = bars[-1]["c"]
    bull_obs, bear_obs = [], []

    for i in range(len(bars) - 4):
        c = bars[i]
        nxt = bars[i+1:i+4]

        if c["c"] < c["o"]:  # bearish candle → potential bullish OB
            if all(n["c"] > n["o"] for n in nxt) and nxt[-1]["c"] > c["o"]:
                bull_obs.append({"hi": c["o"], "lo": c["c"], "t": c["t"]})

        if c["c"] > c["o"]:  # bullish candle → potential bearish OB
            if all(n["c"] < n["o"] for n in nxt) and nxt[-1]["c"] < c["o"]:
                bear_obs.append({"hi": c["c"], "lo": c["o"], "t": c["t"]})

    # Active = not yet mitigated
    active_bull = [ob for ob in bull_obs if ob["hi"] < price]
    active_bear = [ob for ob in bear_obs if ob["lo"] > price]

    # Sort by proximity
    active_bull.sort(key=lambda x: price - x["hi"])
    active_bear.sort(key=lambda x: x["lo"] - price)

    return active_bull[:3], active_bear[:3]

# ── Key Levels ────────────────────────────────────────────────────────────
def pivot_points(prev):
    if not prev:
        return {}
    h, l, c = prev["h"], prev["l"], prev["c"]
    p = (h + l + c) / 3
    return {
        "R3": h + 2 * (p - l),
        "R2": p + (h - l),
        "R1": 2 * p - l,
        "PP": p,
        "S1": 2 * p - h,
        "S2": p - (h - l),
        "S3": l - 2 * (h - p),
    }

def swing_levels(bars, wing=3):
    highs, lows = [], []
    for i in range(wing, len(bars) - wing):
        if all(bars[i]["h"] >= bars[j]["h"] for j in range(i - wing, i + wing + 1) if j != i):
            highs.append(bars[i]["h"])
        if all(bars[i]["l"] <= bars[j]["l"] for j in range(i - wing, i + wing + 1) if j != i):
            lows.append(bars[i]["l"])
    return highs[-4:], lows[-4:]

def round_numbers(price, step=5, spread=3):
    base = round(price / step) * step
    return sorted([base + i * step for i in range(-spread, spread + 1)],
                  key=lambda x: abs(x - price))

# ── Chart ─────────────────────────────────────────────────────────────────
def draw_chart(bars, e9_vals, e21_vals, rsi_vals):
    n = min(60, len(bars))
    disp = bars[-n:]
    xs   = list(range(n))

    opens  = [b["o"] for b in disp]
    highs  = [b["h"] for b in disp]
    lows   = [b["l"] for b in disp]
    closes = [b["c"] for b in disp]
    vols   = [b["v"] for b in disp]
    e9     = e9_vals[-n:]
    e21    = e21_vals[-n:]
    rsi_d  = rsi_vals[-n:]

    try:
        # ── Price panel ───────────────────────────────────────────────────
        plt.clf()
        plt.subplots(3, 1)

        plt.subplot(1, 1)
        plt.canvas_color("black")
        plt.axes_color("black")
        plt.ticks_color("white")
        plt.plotsize(100, 22)
        plt.title(f"SPY  5-min  |  {disp[-1]['c']:.2f}  |  last {n} bars")

        try:
            plt.candlestick(xs, {"Open": opens, "High": highs,
                                 "Low": lows,   "Close": closes})
        except Exception:
            plt.plot(xs, closes, color="white", label="Price")

        plt.plot(xs, e9,  color="cyan",   label="EMA9")
        plt.plot(xs, e21, color="yellow", label="EMA21")

        # ── RSI panel ─────────────────────────────────────────────────────
        plt.subplot(2, 1)
        plt.canvas_color("black")
        plt.axes_color("black")
        plt.ticks_color("white")
        plt.plotsize(100, 8)
        plt.title("RSI(14)")
        plt.plot(xs, rsi_d, color="magenta", label="RSI")
        plt.hline(70, color="red")
        plt.hline(30, color="green")

        # ── Volume panel ──────────────────────────────────────────────────
        plt.subplot(3, 1)
        plt.canvas_color("black")
        plt.axes_color("black")
        plt.ticks_color("white")
        plt.plotsize(100, 6)
        plt.title("Volume")
        colors = ["green" if closes[i] >= opens[i] else "red" for i in range(n)]
        plt.bar(xs, vols, color=colors)

        plt.show()

    except Exception as e:
        # Fallback: simple price line
        plt.clf()
        plt.canvas_color("black")
        plt.axes_color("black")
        plt.ticks_color("white")
        plt.plotsize(100, 20)
        plt.title(f"SPY 5-min  |  {disp[-1]['c']:.2f}")
        plt.plot(xs, closes, color="white", label="Close")
        plt.plot(xs, e9,     color="cyan",  label="EMA9")
        plt.plot(xs, e21,    color="yellow",label="EMA21")
        plt.show()

# ── Analysis ──────────────────────────────────────────────────────────────
def analyze(bars, prev_bar=None):
    closes  = [b["c"] for b in bars]
    volumes = [b["v"] for b in bars]

    e9_vals  = ema(closes, 9)
    e21_vals = ema(closes, 21)
    rsi_vals = rsi_series(closes)

    price     = closes[-1]
    e9        = e9_vals[-1]
    e21       = e21_vals[-1]
    rsi_v     = rsi_vals[-1]
    vwap_v    = vwap_calc(bars)
    avg_vol   = sum(volumes[:-1]) / max(len(volumes) - 1, 1)
    vol_ratio = volumes[-1] / avg_vol if avg_vol else 1.0
    mv, ms, mh = macd_calc(closes)
    bu, bm, bl = bollinger(closes)
    atr_v     = atr_calc(bars)

    bull_obs, bear_obs = detect_order_blocks(bars)
    pivots             = pivot_points(prev_bar)
    sh, sl             = swing_levels(bars)
    rounds             = round_numbers(price)[:5]

    score   = 0
    reasons = []  # (tag, text)  tag: bull | bear | neutral

    def add(tag, text, pts=0):
        reasons.append((tag, text))
        nonlocal score
        score += pts

    # ── EMA trend
    if e9 > e21:
        add("bull", f"EMA9 {e9:.2f} > EMA21 {e21:.2f}  → uptrend", +1)
    else:
        add("bear", f"EMA9 {e9:.2f} < EMA21 {e21:.2f}  → downtrend", -1)

    # ── VWAP
    if price > vwap_v:
        add("bull", f"Price {price:.2f} above VWAP {vwap_v:.2f}  → buyers in control", +1)
    else:
        add("bear", f"Price {price:.2f} below VWAP {vwap_v:.2f}  → sellers in control", -1)

    # ── RSI momentum
    if rsi_v > 55:
        add("bull", f"RSI {rsi_v:.1f}  → bullish momentum", +1)
    elif rsi_v < 45:
        add("bear", f"RSI {rsi_v:.1f}  → bearish momentum", -1)
    else:
        add("neutral", f"RSI {rsi_v:.1f}  → neutral zone")

    # RSI extremes
    if rsi_v > 75:
        add("bear", f"RSI overbought ({rsi_v:.1f})  → calls risky / fade zone", -1)
    elif rsi_v < 25:
        add("bull", f"RSI oversold ({rsi_v:.1f})  → puts risky / bounce zone", +1)

    # ── MACD
    if mh > 0 and mv > ms:
        add("bull", f"MACD {mv:.3f} > Signal {ms:.3f}  hist {mh:+.4f}  → bullish", +1)
    elif mh < 0 and mv < ms:
        add("bear", f"MACD {mv:.3f} < Signal {ms:.3f}  hist {mh:+.4f}  → bearish", -1)
    else:
        add("neutral", f"MACD {mv:.3f}  Signal {ms:.3f}  hist {mh:+.4f}  → crossover zone")

    # ── Bollinger Bands
    bb_pct = (price - bl) / (bu - bl) * 100 if bu != bl else 50
    if price > bu:
        add("bear", f"Price above BB upper {bu:.2f}  → overbought / potential reversal", -1)
    elif price < bl:
        add("bull", f"Price below BB lower {bl:.2f}  → oversold / potential bounce", +1)
    else:
        tag = "bull" if bb_pct > 50 else "bear"
        add(tag, f"BB {bl:.2f}─{bm:.2f}─{bu:.2f}  position {bb_pct:.0f}%")

    # ── Volume
    if vol_ratio >= 1.5:
        pts = +1 if score > 0 else -1
        add("bull" if pts > 0 else "bear",
            f"Volume {vol_ratio:.1f}x avg  → strong conviction", pts)
    elif vol_ratio >= 1.2:
        add("neutral", f"Volume {vol_ratio:.1f}x avg  → above-average")
    else:
        add("neutral", f"Volume {vol_ratio:.1f}x avg  → light / unconfirmed")

    # ── ATR context
    add("neutral", f"ATR {atr_v:.2f}  → avg bar range  |  1-sigma target: {price+atr_v:.2f} / {price-atr_v:.2f}")

    # ── Order blocks
    for ob in bull_obs[:2]:
        dist = price - ob["hi"]
        add("bull", f"Bullish OB  ${ob['lo']:.2f}–${ob['hi']:.2f}  (support, {dist:.2f} below price)")
    for ob in bear_obs[:2]:
        dist = ob["lo"] - price
        add("bear", f"Bearish OB  ${ob['lo']:.2f}–${ob['hi']:.2f}  (resistance, {dist:.2f} above price)")

    # ── Pivot proximity
    if pivots:
        for name, val in pivots.items():
            if abs(val - price) < atr_v * 1.5:
                tag = "bull" if val <= price else "bear"
                add(tag, f"Near pivot {name} @ ${val:.2f}  (Δ{price-val:+.2f})")

    return signal_from_score(score), reasons, score, {
        "price": price, "e9": e9, "e21": e21, "rsi": rsi_v,
        "vwap": vwap_v, "vol_ratio": vol_ratio,
        "macd": (mv, ms, mh), "bb": (bu, bm, bl), "atr": atr_v,
        "bull_obs": bull_obs, "bear_obs": bear_obs,
        "pivots": pivots, "swing_highs": sh, "swing_lows": sl,
        "rounds": rounds, "prev_bar": prev_bar,
        "e9_vals": e9_vals, "e21_vals": e21_vals, "rsi_vals": rsi_vals,
    }

def signal_from_score(score):
    if score >= 2:
        return "CALLS"
    if score <= -2:
        return "PUTS"
    return "WAIT"

def print_enter_now(signal, score):
    if abs(score) < ENTER_NOW_THRESHOLD:
        return
    is_calls = signal == "CALLS"
    bg   = BG_G if is_calls else BG_R
    side = "CALLS" if is_calls else "PUTS"
    pad  = " " * 62
    line = f"{'  ██████  ENTER NOW — ' + side + '  ██████':^62}"
    sub  = f"{'Score ' + str(score) + ' | Very High Confidence':^62}"
    print(f"\n{B}{bg}{BK}{pad}{X}")
    print(f"{B}{bg}{BK}{line}{X}")
    print(f"{B}{bg}{BK}{sub}{X}")
    print(f"{B}{bg}{BK}{pad}{X}\n")

# ── Dashboard ─────────────────────────────────────────────────────────────
def col(tag):
    return {"bull": G, "bear": R, "neutral": W}.get(tag, W)

def print_dashboard(signal, reasons, score, data):
    now_et = datetime.now(ET).strftime("%I:%M %p ET")
    price  = data["price"]
    sig_c  = {"CALLS": G, "PUTS": R, "WAIT": Y}[signal]
    DIV    = f"{DM}{'─' * 62}{X}"

    print(f"\n{DIV}")
    print(f"  {B}SPY Signal Scanner{X}  |  {now_et}")
    print(DIV)

    # ── Signal headline
    score_c = G if score > 0 else (R if score < 0 else Y)
    print(f"\n  Signal : {B}{sig_c}{signal}{X}   "
          f"Score : {B}{score_c}{score:+d}{X}   "
          f"SPY @ {B}${price:.2f}{X}\n")

    print_enter_now(signal, score)

    # ── Indicators table
    e9, e21  = data["e9"], data["e21"]
    rsi_v    = data["rsi"]
    vwap_v   = data["vwap"]
    mv,ms,mh = data["macd"]
    bu,bm,bl = data["bb"]
    atr_v    = data["atr"]
    vr       = data["vol_ratio"]

    print(f"  {C}INDICATORS{X}")
    print(f"  {'EMA9':<10} {e9:>8.2f}   {'EMA21':<10} {e21:>8.2f}   Δ {e9-e21:+.2f}")
    print(f"  {'RSI':<10} {rsi_v:>8.1f}   {'VWAP':<10} {vwap_v:>8.2f}   ATR {atr_v:.2f}")
    print(f"  {'MACD':<10} {mv:>8.4f}   {'Signal':<10} {ms:>8.4f}   Hist {mh:+.4f}")
    vr_c = G if vr >= 1.3 else (Y if vr >= 0.9 else R)
    print(f"  {'BB Upper':<10} {bu:>8.2f}   {'BB Mid':<10} {bm:>8.2f}   BB Lower {bl:.2f}")
    print(f"  {'Vol Ratio':<10} {vr_c}{vr:>7.2f}x{X}")

    # ── Key Levels
    print(f"\n  {C}KEY LEVELS{X}")

    prev = data["prev_bar"]
    if prev:
        pdate = datetime.fromisoformat(prev["t"].replace("Z","+00:00")).astimezone(ET).strftime("%b %d")
        print(f"  Prev Day ({pdate})  H ${prev['h']:.2f}  L ${prev['l']:.2f}  C ${prev['c']:.2f}")

    pivots = data["pivots"]
    if pivots:
        def pv(name):
            v = pivots.get(name, 0)
            c = G if v < price else R
            return f"{c}{name} {v:.2f}{X}"
        print(f"  Pivots  {pv('R2')}  {pv('R1')}  {pv('PP')}  {pv('S1')}  {pv('S2')}")

    sh, sl = data["swing_highs"], data["swing_lows"]
    if sh:
        print(f"  Swing Highs  " + "  ".join(f"{R}${v:.2f}{X}" for v in sh))
    if sl:
        print(f"  Swing Lows   " + "  ".join(f"{G}${v:.2f}{X}" for v in sl))

    rounds = data["rounds"]
    print(f"  Round #s     " + "  ".join(
        f"{B}${v:.0f}{X}" if abs(v - price) < 1 else f"${v:.0f}"
        for v in rounds
    ))

    # ── Order Blocks
    print(f"\n  {C}ORDER BLOCKS{X}")
    bull_obs = data["bull_obs"]
    bear_obs = data["bear_obs"]

    if bear_obs:
        for ob in bear_obs:
            dist = ob["lo"] - price
            print(f"  {R}▼ Bearish OB  ${ob['lo']:.2f}–${ob['hi']:.2f}   {dist:.2f} above price{X}")
    else:
        print(f"  {DM}No active bearish order blocks{X}")

    if bull_obs:
        for ob in bull_obs:
            dist = price - ob["hi"]
            print(f"  {G}▲ Bullish OB  ${ob['lo']:.2f}–${ob['hi']:.2f}   {dist:.2f} below price{X}")
    else:
        print(f"  {DM}No active bullish order blocks{X}")

    # ── Analysis breakdown
    print(f"\n  {C}ANALYSIS{X}")
    for tag, text in reasons:
        c = col(tag)
        icon = "▲" if tag == "bull" else ("▼" if tag == "bear" else "─")
        print(f"  {c}{icon} {text}{X}")

    print(f"\n{DIV}\n")

# ── Main ──────────────────────────────────────────────────────────────────
def main():
    print(f"\n{B}SPY Enhanced Signal Scanner{X}")
    print(f"Chart + Order Blocks + Key Levels + Full Indicators")
    print(f"Scanning every {INTERVAL // 60} min  |  Ctrl+C to stop\n")

    while True:
        now_et = datetime.now(ET)

        if not is_market_open():
            print(f"[{now_et.strftime('%I:%M %p ET')}] Market closed — checking in 1 min...")
            time.sleep(60)
            continue

        try:
            bars     = get_bars()
            prev_bar = get_prev_day_bar()

            if len(bars) < 30:
                print("Not enough data yet. Retrying in 30s...")
                time.sleep(30)
                continue

            signal, reasons, score, data = analyze(bars, prev_bar)

            draw_chart(bars, data["e9_vals"], data["e21_vals"], data["rsi_vals"])
            print_dashboard(signal, reasons, score, data)

        except requests.HTTPError as e:
            print(f"API error: {e}")
        except KeyboardInterrupt:
            print("\nStopped.")
            break
        except Exception as e:
            import traceback
            traceback.print_exc()

        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
