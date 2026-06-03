#!/usr/bin/env python3
"""One-shot SPY read — prints signal line and exits."""
import os, requests, warnings, sys
warnings.filterwarnings("ignore")
from datetime import datetime, time as dtime
import pytz
from dotenv import load_dotenv

load_dotenv()
API_KEY    = os.environ["ALPACA_API_KEY"]
SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]
SYMBOL     = "SPY"
BASE_URL   = "https://data.alpaca.markets"
HEADERS    = {"APCA-API-KEY-ID": API_KEY, "APCA-API-SECRET-KEY": SECRET_KEY}
ET         = pytz.timezone("America/New_York")

def get_bars():
    r = requests.get(f"{BASE_URL}/v2/stocks/{SYMBOL}/bars", headers=HEADERS,
                     params={"timeframe": "5Min", "limit": 100, "feed": "iex"}, timeout=10)
    r.raise_for_status()
    return r.json().get("bars", [])

def get_prev_day_bar():
    r = requests.get(f"{BASE_URL}/v2/stocks/{SYMBOL}/bars", headers=HEADERS,
                     params={"timeframe": "1Day", "limit": 5, "feed": "iex"}, timeout=10)
    r.raise_for_status()
    bars = r.json().get("bars", [])
    today = datetime.now(ET).date()
    for bar in reversed(bars):
        d = datetime.fromisoformat(bar["t"].replace("Z", "+00:00")).astimezone(ET).date()
        if d < today:
            return bar
    return bars[-2] if len(bars) >= 2 else None

def ema(values, period):
    k = 2 / (period + 1)
    result = [values[0]]
    for v in values[1:]:
        result.append(v * k + result[-1] * (1 - k))
    return result

def rsi(closes, period=14):
    if len(closes) < period + 1: return 50.0
    gains = [max(closes[i]-closes[i-1], 0) for i in range(1, len(closes))]
    losses = [max(closes[i-1]-closes[i], 0) for i in range(1, len(closes))]
    ag = sum(gains[-period:]) / period
    al = sum(losses[-period:]) / period
    return 100.0 if al == 0 else 100 - (100 / (1 + ag / al))

def macd_calc(closes, fast=12, slow=26, signal=9):
    if len(closes) < slow + signal: return 0.0, 0.0, 0.0
    ef = ema(closes, fast); es = ema(closes, slow)
    ml = [f - s for f, s in zip(ef, es)]
    sl = ema(ml, signal)
    hist = [m - s for m, s in zip(ml, sl)]
    return ml[-1], sl[-1], hist[-1]

def bollinger(closes, period=20, k=2):
    if len(closes) < period: p = closes[-1]; return p, p, p
    recent = closes[-period:]
    mid = sum(recent) / period
    sd = (sum((c - mid)**2 for c in recent) / period)**0.5
    return mid + k*sd, mid, mid - k*sd

def atr_calc(bars, period=14):
    if len(bars) < 2: return 0.0
    trs = [max(bars[i]["h"]-bars[i]["l"], abs(bars[i]["h"]-bars[i-1]["c"]), abs(bars[i]["l"]-bars[i-1]["c"]))
           for i in range(1, len(bars))]
    return sum(trs[-period:]) / min(len(trs), period)

def vwap_calc(bars):
    tp_vol = sum((b["h"]+b["l"]+b["c"])/3 * b["v"] for b in bars)
    vol    = sum(b["v"] for b in bars)
    return tp_vol / vol if vol else 0.0

def analyze(bars):
    closes = [b["c"] for b in bars]
    price  = closes[-1]
    e9v    = ema(closes, 9);  e9  = e9v[-1]
    e21v   = ema(closes, 21); e21 = e21v[-1]
    rsi_v  = rsi(closes)
    vwap_v = vwap_calc(bars)
    mv, ms, mh = macd_calc(closes)
    bu, bm, bl = bollinger(closes)
    atr_v  = atr_calc(bars)
    vols   = [b["v"] for b in bars]
    vol_avg = sum(vols[-20:]) / 20
    vol_ratio = vols[-1] / vol_avg if vol_avg else 1.0

    score = 0
    tags  = []

    if e9 > e21:  score += 1; tags.append(f"EMA bull ({e9:.2f}>{e21:.2f})")
    else:         score -= 1; tags.append(f"EMA bear ({e9:.2f}<{e21:.2f})")

    if price > vwap_v: score += 1; tags.append(f"Above VWAP {vwap_v:.2f}")
    else:              score -= 1; tags.append(f"Below VWAP {vwap_v:.2f}")

    if rsi_v > 55:   score += 1; tags.append(f"RSI {rsi_v:.1f} bull")
    elif rsi_v < 45: score -= 1; tags.append(f"RSI {rsi_v:.1f} bear")
    else:            tags.append(f"RSI {rsi_v:.1f} neutral")

    if rsi_v > 75:   score -= 1; tags.append("RSI overbought")
    elif rsi_v < 25: score += 1; tags.append("RSI oversold")

    if mh > 0 and mv > ms:   score += 1; tags.append(f"MACD bull hist {mh:+.4f}")
    elif mh < 0 and mv < ms: score -= 1; tags.append(f"MACD bear hist {mh:+.4f}")
    else:                     tags.append(f"MACD cross hist {mh:+.4f}")

    if price > bu:   score -= 1; tags.append(f"Above BB upper {bu:.2f}")
    elif price < bl: score += 1; tags.append(f"Below BB lower {bl:.2f}")

    if vol_ratio >= 1.5:
        pts = +1 if score > 0 else -1
        score += pts; tags.append(f"Vol {vol_ratio:.1f}x {'conf bull' if pts>0 else 'conf bear'}")

    if score >= 2:   sig = "CALLS"
    elif score <= -2: sig = "PUTS"
    else:             sig = "WAIT"

    confidence = "VERY HIGH" if abs(score) >= 4 else "HIGH" if abs(score) == 3 else "MODERATE" if abs(score) == 2 else "LOW"

    return sig, score, confidence, price, vwap_v, rsi_v, e9, e21, atr_v, tags

def main():
    now_et = datetime.now(ET)
    is_open = now_et.weekday() < 5 and dtime(9,30) <= now_et.time() <= dtime(16,0)
    time_str = now_et.strftime("%I:%M %p ET")

    try:
        bars = get_bars()
        if len(bars) < 30:
            print(f"[{time_str}] NOT ENOUGH DATA")
            return

        sig, score, conf, price, vwap, rsi_v, e9, e21, atr, tags = analyze(bars)

        status = "OPEN" if is_open else "CLOSED"
        print(f"\n{'='*50}")
        print(f"  SPY READ — {time_str} [{status}]")
        print(f"{'='*50}")
        print(f"  SIGNAL     : {sig}")
        print(f"  SCORE      : {score:+d}")
        print(f"  CONFIDENCE : {conf}")
        print(f"  PRICE      : ${price:.2f}")
        print(f"  VWAP       : ${vwap:.2f}  ({'above' if price>vwap else 'below'})")
        print(f"  RSI        : {rsi_v:.1f}")
        print(f"  EMA9/21    : {e9:.2f} / {e21:.2f}")
        print(f"  ATR        : {atr:.2f}")
        print(f"  REASONS    :")
        for t in tags:
            print(f"    • {t}")
        if abs(score) >= 4:
            side = "CALLS" if sig == "CALLS" else "PUTS"
            print(f"\n  !! ENTER NOW — {side} !! (score {score:+d})")
        print(f"{'='*50}\n")
        sys.stdout.flush()

    except Exception as e:
        print(f"[{time_str}] ERROR: {e}")
        sys.stdout.flush()

if __name__ == "__main__":
    main()
