#!/usr/bin/env python3
"""
0DTE Signal Backtest
────────────────────
Replays 6 months of historical 5m bars for SPY / QQQ / TSLA through the
exact same scoring logic used by scanner.py, simulates entries when the
strategy would say "ENTER NOW", and measures whether price moved in the
right direction.

Entry  : bar close when score >= MIN_SCORE + core_aligned + market hours OK
Exit   : T1 (+0.5 ATR), T2 (+1 ATR), T3 (+2 ATR), or Stop (-1 ATR)
         If none of those hit → close at end of trading day

Run:
    python3 backtest.py
    python3 backtest.py --score 7        # stricter entry threshold
    python3 backtest.py --symbols SPY    # single symbol
    python3 backtest.py --days 90        # shorter lookback
"""

import os
import sys
import time
import argparse
import requests
from datetime import datetime, timedelta, time as dtime
from collections import defaultdict
import pytz
from dotenv import load_dotenv

load_dotenv()

API_KEY    = os.environ["ALPACA_API_KEY"]
SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]
BASE_URL   = "https://data.alpaca.markets"
HEADERS    = {"APCA-API-KEY-ID": API_KEY, "APCA-API-SECRET-KEY": SECRET_KEY}
ET         = pytz.timezone("America/New_York")


# ── Fetch historical bars (handles pagination) ────────────────────────────

def fetch_all_bars(symbol, timeframe="5Min", days_back=180):
    end   = datetime.now(ET)
    start = end - timedelta(days=days_back)
    start_iso = start.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()

    all_bars   = []
    page_token = None

    while True:
        params = {
            "timeframe": timeframe,
            "start":     start_iso,
            "limit":     10000,
            "sort":      "asc",
        }
        if page_token:
            params["page_token"] = page_token

        try:
            r = requests.get(
                f"{BASE_URL}/v2/stocks/{symbol}/bars",
                headers=HEADERS, params=params, timeout=30,
            )
            r.raise_for_status()
        except Exception as e:
            print(f"  ⚠ API error fetching {symbol}: {e}")
            break

        data       = r.json()
        bars       = data.get("bars", [])
        all_bars.extend(bars)
        page_token = data.get("next_page_token")

        print(f"  {symbol}: {len(all_bars)} bars fetched…", end="\r", flush=True)

        if not page_token or not bars:
            break
        time.sleep(0.3)   # respect rate limits

    print(f"  {symbol}: {len(all_bars)} bars total.          ")
    return all_bars


# ── Indicator helpers (mirrors scanner.py exactly) ────────────────────────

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

def macd_calc(closes, fast=12, slow=26, signal_period=9):
    if len(closes) < slow + signal_period:
        return 0.0, 0.0, 0.0
    ef = ema(closes, fast)
    es = ema(closes, slow)
    ml = [f - s for f, s in zip(ef, es)]
    sl = ema(ml, signal_period)
    return ml[-1], sl[-1], ml[-1] - sl[-1]

def bollinger(closes, period=20, k=2):
    if len(closes) < period:
        p = closes[-1]; return p, p, p
    recent = closes[-period:]
    mid = sum(recent) / period
    sd  = (sum((c - mid) ** 2 for c in recent) / period) ** 0.5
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

def running_vwap_last(bars):
    """Return day-cumulative VWAP at the last bar (resets on date change)."""
    cum_tp_vol = cum_vol = 0.0
    prev_date  = None
    vwap       = 0.0
    for b in bars:
        d = datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(ET).date()
        if d != prev_date:
            cum_tp_vol = cum_vol = 0.0
            prev_date  = d
        tp = (b["h"] + b["l"] + b["c"]) / 3
        cum_tp_vol += tp * b["v"]
        cum_vol    += b["v"]
        vwap = cum_tp_vol / cum_vol if cum_vol else 0.0
    return vwap

def ema_slope_pct(vals, lookback=3):
    if len(vals) < lookback + 1:
        return 0.0
    return (vals[-1] - vals[-lookback]) / vals[-lookback] * 100

def detect_order_blocks(bars):
    price = bars[-1]["c"]
    bull_obs, bear_obs = [], []
    for i in range(len(bars) - 4):
        c   = bars[i]
        nxt = bars[i+1:i+4]
        if c["c"] < c["o"]:
            if all(n["c"] > n["o"] for n in nxt) and nxt[-1]["c"] > c["o"]:
                bull_obs.append({"hi": c["o"], "lo": c["c"]})
        if c["c"] > c["o"]:
            if all(n["c"] < n["o"] for n in nxt) and nxt[-1]["c"] < c["o"]:
                bear_obs.append({"hi": c["c"], "lo": c["o"]})
    active_bull = sorted([ob for ob in bull_obs if ob["hi"] < price + price * 0.002],
                         key=lambda x: price - x["hi"])
    active_bear = sorted([ob for ob in bear_obs if ob["lo"] > price - price * 0.002],
                         key=lambda x: x["lo"] - price)
    return active_bull[:3], active_bear[:3]

def get_opening_range_for_date(bars, target_date):
    or_bars = [
        b for b in bars
        if (lambda dt: dt.date() == target_date and dtime(9, 30) <= dt.time() < dtime(9, 45))
           (datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(ET))
    ]
    if not or_bars:
        return None, None
    return max(b["h"] for b in or_bars), min(b["l"] for b in or_bars)

def get_time_window(t):
    """Returns (status_str, is_tradeable)."""
    if dtime(9, 30) <= t < dtime(9, 45):  return "AVOID_OPEN",  False
    if dtime(9, 45) <= t < dtime(11, 30): return "PRIME",       True
    if dtime(11, 30) <= t < dtime(13, 0): return "LUNCH_CHOP",  False
    if dtime(13, 0) <= t < dtime(15, 30): return "AFTERNOON",   True
    if dtime(15, 30) <= t < dtime(16, 0): return "EOD_GAMMA",   False
    return "CLOSED", False


# ── Signal computation (mirrors scanner.py analyze()) ─────────────────────

def compute_signal(bars):
    """
    Run the full strategy on a window of bars.
    Returns a dict or None if there aren't enough bars.
    """
    if len(bars) < 35:
        return None

    closes   = [b["c"] for b in bars]
    e9_vals  = ema(closes, 9)
    e21_vals = ema(closes, 21)
    price    = closes[-1]

    vwap_v   = running_vwap_last(bars)
    atr_v    = atr_calc(bars)
    e9_slp   = ema_slope_pct(e9_vals)
    rsi_v    = rsi_single(closes)
    mv, ms, mh = macd_calc(closes)
    bu, bm, bl = bollinger(closes)

    vol_list = [b["v"] for b in bars]
    avg_vol  = sum(vol_list[:-1]) / max(len(vol_list) - 1, 1)
    vol_ratio = vol_list[-1] / avg_vol if avg_vol else 1.0

    bull_obs, bear_obs = detect_order_blocks(bars)

    cur_dt     = datetime.fromisoformat(bars[-1]["t"].replace("Z", "+00:00")).astimezone(ET)
    orh, orl   = get_opening_range_for_date(bars, cur_dt.date())
    time_status, time_safe = get_time_window(cur_dt.time())

    e9  = e9_vals[-1]
    e21 = e21_vals[-1]

    score      = 0
    setup_type = "TREND CONTINUATION"

    # ── Layer 1: Directional bias
    ema_bull  = e9 > e21
    vwap_bull = price > vwap_v
    score += 2 if ema_bull  else -2
    score += 2 if vwap_bull else -2
    core_aligned = (ema_bull == vwap_bull)

    # ── Layer 2a: ORB (only score as ORB BREAKOUT/BREAKDOWN if within 1 ATR of level)
    if orh is not None and orl is not None:
        if price > orh:
            ext = (price - orh) / atr_v if atr_v else 0
            if ext < 1.0:
                setup_type = "ORB BREAKOUT"
                score += 2
            elif ext < 2.5:
                score += 1   # extended — still directional but reduced pts
        elif price < orl:
            ext = (orl - price) / atr_v if atr_v else 0
            if ext < 1.0:
                setup_type = "ORB BREAKDOWN"
                score -= 2
            elif ext < 2.5:
                score -= 1

    # ── Layer 2b: VWAP Bounce
    vwap_dist_atr = abs(price - vwap_v) / atr_v if atr_v else 99
    if vwap_dist_atr <= 0.35 and core_aligned:
        if ema_bull and vwap_bull:
            setup_type = "VWAP BOUNCE"
            score += 2
        elif not ema_bull and not vwap_bull:
            setup_type = "VWAP BOUNCE"
            score -= 2

    # ── Layer 2c: Order blocks
    for ob in bull_obs[:2]:
        in_zone   = ob["lo"] <= price <= ob["hi"] + atr_v * 0.15
        just_above = 0 < (price - ob["hi"]) <= atr_v * 0.3
        if in_zone:    score += 2; break
        elif just_above: score += 1; break

    for ob in bear_obs[:2]:
        in_zone   = ob["lo"] - atr_v * 0.15 <= price <= ob["hi"]
        just_below = 0 < (ob["lo"] - price) <= atr_v * 0.3
        if in_zone:    score -= 2; break
        elif just_below: score -= 1; break

    # ── Layer 3: Confirmation
    if e9_slp > 0.06:    score += 1
    elif e9_slp < -0.06: score -= 1

    if rsi_v >= 60:   score += 1
    elif rsi_v <= 40: score -= 1
    if rsi_v > 78:   score -= 1
    elif rsi_v < 22:  score += 1

    if mh > 0.001 and mv > ms:    score += 1
    elif mh < -0.001 and mv < ms: score -= 1

    bb_pct = (price - bl) / (bu - bl) * 100 if bu != bl else 50
    if price > bu:    score -= 1
    elif price < bl:  score += 1
    elif bb_pct > 65: score += 1
    elif bb_pct < 35: score -= 1

    if len(bars) >= 12:
        recent = bars[-12:]
        highs = [b["h"] for b in recent]; lows = [b["l"] for b in recent]
        mid   = len(highs) // 2
        hh = highs[-1] > max(highs[:mid]); hl = lows[-1] > min(lows[:mid])
        lh = highs[-1] < max(highs[:mid]); ll = lows[-1] < min(lows[:mid])
        if hh and hl:   score += 1
        elif ll and lh: score -= 1

    if vol_ratio >= 2.0:
        score += 1 if score > 0 else -1

    signal = "CALLS" if score >= 3 else "PUTS" if score <= -3 else "WAIT"

    abs_score = abs(score)
    if not core_aligned:
        confidence = "LOW" if abs_score >= 4 else "WEAK"
    else:
        confidence = (
            "VERY HIGH" if abs_score >= 9 else
            "HIGH"      if abs_score >= 7 else
            "MODERATE"  if abs_score >= 5 else
            "LOW"       if abs_score >= 3 else "WEAK"
        )

    return {
        "signal":       signal,
        "score":        score,
        "confidence":   confidence,
        "core_aligned": core_aligned,
        "setup_type":   setup_type,
        "atr":          atr_v,
        "price":        price,
        "time_status":  time_status,
        "time_safe":    time_safe,
        "bar_dt":       cur_dt,
    }


# ── Trade exit simulation ─────────────────────────────────────────────────

def simulate_trade(all_bars, entry_idx, direction, entry_price, atr, max_bars=36):
    """
    Walk forward from entry_idx looking for:
      - Stop loss  at -1.0 ATR
      - Target T1  at +0.5 ATR  (partial, but we record hit)
      - Target T2  at +1.0 ATR  (exit if hit)
      - Target T3  at +2.0 ATR  (exit if hit)
      - EOD        close if we reach the next trading day
      - Timeout    after max_bars bars (default 36 = 3 h on 5m)
    """
    t1   = entry_price + atr * 0.5 if direction == "CALLS" else entry_price - atr * 0.5
    t2   = entry_price + atr       if direction == "CALLS" else entry_price - atr
    t3   = entry_price + atr * 2   if direction == "CALLS" else entry_price - atr * 2
    stop = entry_price - atr       if direction == "CALLS" else entry_price + atr

    entry_date  = datetime.fromisoformat(
        all_bars[entry_idx]["t"].replace("Z", "+00:00")
    ).astimezone(ET).date()

    hit_t1 = hit_t2 = hit_t3 = False
    exit_price    = entry_price
    exit_reason   = "timeout"
    bars_held     = 0
    stop_at_be    = False   # True once T1 is hit → stop moves to breakeven

    for j in range(1, max_bars + 1):
        idx = entry_idx + j
        if idx >= len(all_bars):
            exit_price  = all_bars[min(entry_idx + j - 1, len(all_bars) - 1)]["c"]
            exit_reason = "end_of_data"
            bars_held   = j - 1
            break

        bar    = all_bars[idx]
        bar_dt = datetime.fromisoformat(bar["t"].replace("Z", "+00:00")).astimezone(ET)

        # Close at end of day — don't carry overnight
        if bar_dt.date() != entry_date:
            exit_price  = all_bars[idx - 1]["c"]
            exit_reason = "eod_close" if not stop_at_be else "be_eod"
            bars_held   = j - 1
            break

        # Determine the active stop level:
        # After T1 is hit, move stop to breakeven (this is the key improvement)
        active_stop = entry_price if stop_at_be else stop

        # Stop hit
        if direction == "CALLS" and bar["l"] <= active_stop:
            exit_price  = active_stop
            exit_reason = "be_stop" if stop_at_be else "stop_loss"
            bars_held   = j
            break
        if direction == "PUTS" and bar["h"] >= active_stop:
            exit_price  = active_stop
            exit_reason = "be_stop" if stop_at_be else "stop_loss"
            bars_held   = j
            break

        # Target hits (intrabar)
        if direction == "CALLS":
            if not hit_t1 and bar["h"] >= t1: hit_t1 = True; stop_at_be = True
            if not hit_t2 and bar["h"] >= t2: hit_t2 = True
            if not hit_t3 and bar["h"] >= t3: hit_t3 = True
        else:
            if not hit_t1 and bar["l"] <= t1: hit_t1 = True; stop_at_be = True
            if not hit_t2 and bar["l"] <= t2: hit_t2 = True
            if not hit_t3 and bar["l"] <= t3: hit_t3 = True

        # Exit at T3 (best target)
        if hit_t3:
            exit_price  = t3
            exit_reason = "T3"
            bars_held   = j
            break
        # Exit at T2
        if hit_t2:
            exit_price  = t2
            exit_reason = "T2"
            bars_held   = j
            break

        bars_held = j

    else:
        # Timeout — exit at last bar close (or BE if stop was moved)
        last = min(entry_idx + max_bars, len(all_bars) - 1)
        exit_price  = max(all_bars[last]["c"], entry_price) if (stop_at_be and direction == "CALLS") \
                      else (min(all_bars[last]["c"], entry_price) if stop_at_be else all_bars[last]["c"])
        exit_reason = "timeout"
        bars_held   = max_bars

    move     = (exit_price - entry_price) if direction == "CALLS" else (entry_price - exit_price)
    move_atr = move / atr if atr else 0

    return {
        "direction":   direction,
        "entry_price": round(entry_price, 2),
        "exit_price":  round(exit_price, 2),
        "exit_reason": exit_reason,
        "move_pts":    round(move, 3),
        "move_atr":    round(move_atr, 3),
        "bars_held":   bars_held,
        "hit_t1":      hit_t1,
        "hit_t2":      hit_t2,
        "hit_t3":      hit_t3,
        "win":         move > 0,
    }


# ── Main walk-forward loop ────────────────────────────────────────────────

def run_backtest(symbol, timeframe="5Min", days_back=180, min_score=6):
    print(f"\n{'─'*55}")
    print(f"  Backtesting {symbol}  ({timeframe}, {days_back} days)")
    print(f"{'─'*55}")

    all_bars = fetch_all_bars(symbol, timeframe, days_back)
    if len(all_bars) < 100:
        print(f"  Not enough bars ({len(all_bars)}). Skipping.")
        return []

    WINDOW   = 120   # bars used for indicator calculation (rolling)
    trades   = []
    cooldown = 0     # bars to wait before next entry (prevents stacking)
    total_bars = len(all_bars)

    i = WINDOW
    while i < total_bars:
        # Progress indicator
        if i % 500 == 0:
            pct = i / total_bars * 100
            print(f"  Progress: {pct:.0f}%  ({len(trades)} trades so far)…", end="\r")

        if cooldown > 0:
            cooldown -= 1
            i += 1
            continue

        # Rolling window of up to WINDOW bars
        window = all_bars[max(0, i - WINDOW):i + 1]
        sig    = compute_signal(window)

        if sig is None:
            i += 1
            continue

        # Entry filter: score high enough + core aligned + safe time window
        if (not sig["time_safe"]
                or sig["signal"] == "WAIT"
                or abs(sig["score"]) < min_score
                or not sig["core_aligned"]):
            i += 1
            continue

        entry_bar   = all_bars[i]
        entry_price = entry_bar["c"]
        atr         = sig["atr"]

        if atr < 0.005:
            i += 1
            continue

        outcome = simulate_trade(all_bars, i, sig["signal"], entry_price, atr)
        outcome.update({
            "symbol":      symbol,
            "setup_type":  sig["setup_type"],
            "score":       sig["score"],
            "confidence":  sig["confidence"],
            "time_status": sig["time_status"],
            "bar_dt":      sig["bar_dt"],
        })
        trades.append(outcome)

        # Skip forward past trade duration + 5-bar cooldown
        cooldown = outcome["bars_held"] + 5
        i += 1

    print(f"  Progress: 100%  ({len(trades)} trades)         ")
    return trades


# ── Report ────────────────────────────────────────────────────────────────

def _pct(n, d):   return f"{n / d * 100:.1f}%" if d else "—"
def _atr(v):      return f"{v:+.2f}x ATR"
def _bar(v, w=20):
    filled = int(abs(v) / 2.0 * w)  # scale: 2.0 ATR = full bar
    ch     = "█" if v >= 0 else "░"
    return ch * min(filled, w)

def generate_report(all_trades, symbols, min_score):
    sep = "═" * 62

    if not all_trades:
        print(f"\n{sep}\n  No trades generated. Try lowering --score.\n{sep}")
        return

    total  = len(all_trades)
    wins   = [t for t in all_trades if t["win"]]
    losses = [t for t in all_trades if not t["win"]]

    avg_win  = sum(t["move_atr"] for t in wins)   / len(wins)   if wins   else 0
    avg_loss = sum(t["move_atr"] for t in losses) / len(losses) if losses else 0

    gross_w = sum(t["move_atr"] for t in wins)
    gross_l = abs(sum(t["move_atr"] for t in losses))
    pf      = gross_w / gross_l if gross_l else float("inf")

    t1_n = sum(1 for t in all_trades if t["hit_t1"])
    t2_n = sum(1 for t in all_trades if t["hit_t2"])
    t3_n = sum(1 for t in all_trades if t["hit_t3"])

    print(f"\n{sep}")
    print(f"  0DTE SIGNAL BACKTEST — RESULTS")
    print(f"  Symbols : {', '.join(symbols)}")
    print(f"  Filter  : score ≥ {min_score} + core_aligned + safe market hours")
    print(f"  Exits   : T1 (+0.5 ATR) / T2 (+1 ATR) / T3 (+2 ATR) / Stop (−1 ATR)")
    print(sep)

    print(f"\n  Total Trades   : {total}")
    print(f"  Win / Loss     : {len(wins)}W / {len(losses)}L  →  {_pct(len(wins), total)} win rate")
    print(f"  Avg Win        : {_atr(avg_win)}")
    print(f"  Avg Loss       : {_atr(avg_loss)}")
    print(f"  Profit Factor  : {pf:.2f}   (>1.5 = good  >2.0 = excellent)")
    print(f"  Expectancy/trd : {_atr((gross_w - gross_l) / total)}")
    print(f"\n  T1 hit  : {t1_n}/{total} ({_pct(t1_n, total)})  — price reached +0.5 ATR")
    print(f"  T2 hit  : {t2_n}/{total} ({_pct(t2_n, total)})  — price reached +1.0 ATR")
    print(f"  T3 hit  : {t3_n}/{total} ({_pct(t3_n, total)})  — price reached +2.0 ATR")

    # ── By setup type ──
    print(f"\n{'─'*62}")
    print(f"  BY SETUP TYPE")
    print(f"{'─'*62}")
    setup_map = defaultdict(list)
    for t in all_trades:
        setup_map[t["setup_type"]].append(t)
    for stype, ts in sorted(setup_map.items(), key=lambda x: -len(x[1])):
        sw  = [t for t in ts if t["win"]]
        avg = sum(t["move_atr"] for t in ts) / len(ts)
        bar = _bar(avg)
        print(f"  {stype:<22}  {len(sw):>3}/{len(ts):<3}  {_pct(len(sw),len(ts)):>6}  "
              f"avg {_atr(avg)}  {bar}")

    # ── By time of day ──
    print(f"\n{'─'*62}")
    print(f"  BY TIME OF DAY")
    print(f"{'─'*62}")
    time_map = defaultdict(list)
    for t in all_trades:
        time_map[t["time_status"]].append(t)
    labels = {"PRIME": "9:45–11:30  PRIME", "AFTERNOON": "1:00–3:30   AFTERNOON",
              "LUNCH_CHOP": "11:30–1:00  LUNCH CHOP", "AVOID_OPEN": "9:30–9:45   AVOID OPEN",
              "EOD_GAMMA":  "3:30–4:00   EOD GAMMA"}
    for ts in ["PRIME", "AFTERNOON", "LUNCH_CHOP", "AVOID_OPEN", "EOD_GAMMA"]:
        ts_trades = time_map.get(ts, [])
        if not ts_trades: continue
        sw  = [t for t in ts_trades if t["win"]]
        avg = sum(t["move_atr"] for t in ts_trades) / len(ts_trades)
        print(f"  {labels[ts]:<22}  {len(sw):>3}/{len(ts_trades):<3}  "
              f"{_pct(len(sw), len(ts_trades)):>6}  avg {_atr(avg)}")

    # ── By symbol ──
    if len(symbols) > 1:
        print(f"\n{'─'*62}")
        print(f"  BY SYMBOL")
        print(f"{'─'*62}")
        sym_map = defaultdict(list)
        for t in all_trades:
            sym_map[t["symbol"]].append(t)
        for sym, ts in sorted(sym_map.items()):
            sw  = [t for t in ts if t["win"]]
            avg = sum(t["move_atr"] for t in ts) / len(ts)
            bar = _bar(avg)
            print(f"  {sym:<8}  {len(sw):>3}/{len(ts):<3}  {_pct(len(sw),len(ts)):>6}  "
                  f"avg {_atr(avg)}  {bar}")

    # ── By confidence ──
    print(f"\n{'─'*62}")
    print(f"  BY CONFIDENCE LEVEL  (does higher confidence = higher win rate?)")
    print(f"{'─'*62}")
    conf_map = defaultdict(list)
    for t in all_trades:
        conf_map[t["confidence"]].append(t)
    for conf in ["VERY HIGH", "HIGH", "MODERATE", "LOW", "WEAK"]:
        ts = conf_map.get(conf, [])
        if not ts: continue
        sw  = [t for t in ts if t["win"]]
        avg = sum(t["move_atr"] for t in ts) / len(ts)
        print(f"  {conf:<12}  {len(sw):>3}/{len(ts):<3}  {_pct(len(sw),len(ts)):>6}  "
              f"avg {_atr(avg)}")

    # ── Exit reasons ──
    print(f"\n{'─'*62}")
    print(f"  EXIT REASONS")
    print(f"{'─'*62}")
    exit_map = defaultdict(int)
    for t in all_trades:
        exit_map[t["exit_reason"]] += 1
    for reason, count in sorted(exit_map.items(), key=lambda x: -x[1]):
        print(f"  {reason:<15}  {count:>4}x  ({_pct(count, total)})")

    # ── Score threshold comparison ──
    print(f"\n{'─'*62}")
    print(f"  SCORE FILTER IMPACT  (current threshold: ≥{min_score})")
    print(f"{'─'*62}")
    for threshold in [3, 5, 6, 7, 8]:
        subset = [t for t in all_trades if abs(t["score"]) >= threshold]
        if not subset: continue
        sw  = [t for t in subset if t["win"]]
        avg = sum(t["move_atr"] for t in subset) / len(subset)
        marker = " ← current" if threshold == min_score else ""
        print(f"  score ≥ {threshold}:  {len(sw)}/{len(subset)}  "
              f"({_pct(len(sw), len(subset))})  avg {_atr(avg)}{marker}")

    # ── Verdict ──
    print(f"\n{sep}")
    if pf >= 2.0 and len(wins) / total >= 0.60:
        verdict = "✅  STRONG EDGE — Win rate + profit factor both solid. Trade it with discipline."
    elif pf >= 1.5 and len(wins) / total >= 0.55:
        verdict = "✅  VIABLE EDGE — Positive expectancy. Apply time/setup filters and trade."
    elif pf >= 1.2:
        verdict = "⚠️   MARGINAL EDGE — Small positive edge. Consider tightening entry filters."
    else:
        verdict = "❌  NO CLEAR EDGE — Strategy needs refinement before live trading."

    print(f"\n  {verdict}\n")
    print(sep)


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="0DTE signal backtest")
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "TSLA"],
                        help="Symbols to backtest (default: SPY QQQ TSLA)")
    parser.add_argument("--score",   type=int, default=6,
                        help="Minimum score to enter a trade (default: 6)")
    parser.add_argument("--days",    type=int, default=180,
                        help="Calendar days of history to test (default: 180)")
    parser.add_argument("--tf",      default="5Min",
                        choices=["1Min", "3Min", "5Min", "15Min"],
                        help="Bar timeframe (default: 5Min)")
    args = parser.parse_args()

    print(f"\n{'═'*62}")
    print(f"  0DTE SIGNAL BACKTEST")
    print(f"  Symbols   : {', '.join(args.symbols)}")
    print(f"  Timeframe : {args.tf}  |  Lookback: {args.days} days")
    print(f"  Min Score : {args.score}  (strategy fires 'ENTER NOW' at this threshold)")
    print(f"{'═'*62}")

    all_trades = []
    for sym in args.symbols:
        trades = run_backtest(sym, args.tf, args.days, args.score)
        all_trades.extend(trades)

    generate_report(all_trades, args.symbols, args.score)
