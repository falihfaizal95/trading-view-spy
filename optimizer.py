#!/usr/bin/env python3
"""
Strategy Parameter Optimizer  (fast edition)
─────────────────────────────────────────────
Two-phase design for speed:

  Phase 1 — Precompute (once per symbol, ~30 sec total, cached to disk)
    Walk every bar window, compute every raw signal: EMA direction, VWAP
    position, ORB state, VWAP-bounce distance, OB proximity, RSI, MACD, etc.
    Store as a compact "feature dict" per bar.

  Phase 2 — Grid search (fast, ~3 min for 324 combos)
    For each param combo, re-score the cached feature dicts — just arithmetic,
    no indicator recalculation.  Then replay the simulated trades.

After finding the best combo on the training set (first 67% of data), it
validates on the held-out test set (last 33%) to check for overfitting.
If the winner beats baseline AND validates well → writes scanner_config.json.
scanner.py reads that file at startup, so the live strategy auto-updates.

Run:
    python3 optimizer.py                          # SPY + QQQ + TSLA, 6 months
    python3 optimizer.py --symbols SPY            # single symbol
    python3 optimizer.py --no-cache               # force fresh bar download
    python3 optimizer.py --days 90                # shorter window
"""

import os, sys, time, json, pickle, argparse, itertools, requests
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
CACHE_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".bar_cache")

# ── Parameter grid ────────────────────────────────────────────────────────
PARAM_GRID = {
    "vwap_bounce_pts":        [2, 3, 4],
    "orb_fresh_pts":          [1, 2, 3],
    "ob_zone_pts":            [1, 2, 3],
    "allow_afternoon":        [True, False],
    "require_specific_setup": [True, False],
    "vwap_bounce_atr":        [0.2, 0.35, 0.5],
}
FIXED_PARAMS = {
    "ema_pts": 2, "vwap_pos_pts": 2, "orb_ext_pts": 1,
    "ob_near_pts": 1, "orb_fresh_atr": 1.0,
}
MIN_TRAIN_TRADES = 30


# ── Bar fetching (with disk cache) ────────────────────────────────────────

def fetch_bars(symbol, timeframe="5Min", days_back=180, force=False):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{symbol}_{timeframe}_{days_back}d.pkl")
    if not force and os.path.exists(path):
        age_h = (time.time() - os.path.getmtime(path)) / 3600
        if age_h < 6:
            with open(path, "rb") as f: bars = pickle.load(f)
            print(f"  {symbol}: {len(bars):,} bars (cache, {age_h:.1f}h old)")
            return bars
    print(f"  {symbol}: downloading…", end="", flush=True)
    start_iso = (datetime.now(ET) - timedelta(days=days_back)).replace(
        hour=0, minute=0, second=0, microsecond=0).isoformat()
    all_bars, page_token = [], None
    while True:
        params = {"timeframe": timeframe, "start": start_iso, "limit": 10000, "sort": "asc"}
        if page_token: params["page_token"] = page_token
        try:
            r = requests.get(f"{BASE_URL}/v2/stocks/{symbol}/bars",
                             headers=HEADERS, params=params, timeout=30)
            r.raise_for_status()
        except Exception as e: print(f" ERROR: {e}"); return []
        data = r.json()
        all_bars.extend(data.get("bars", []))
        page_token = data.get("next_page_token")
        if not page_token or not data.get("bars"): break
        time.sleep(0.25)
    print(f" {len(all_bars):,} bars")
    with open(path, "wb") as f: pickle.dump(all_bars, f)
    return all_bars


# ── Indicator helpers ─────────────────────────────────────────────────────

def _ema(v, p):
    k, o = 2/(p+1), [v[0]]
    for x in v[1:]: o.append(x*k + o[-1]*(1-k))
    return o

def _rsi(c, p=14):
    if len(c) < p+1: return 50.0
    g = [max(c[i]-c[i-1], 0) for i in range(1, len(c))]
    l = [max(c[i-1]-c[i], 0) for i in range(1, len(c))]
    ag = sum(g[-p:])/p; al = sum(l[-p:])/p
    return 100.0 if al == 0 else 100-(100/(1+ag/al))

def _macd(c, f=12, s=26, g=9):
    if len(c) < s+g: return 0., 0., 0.
    ef=_ema(c,f); es=_ema(c,s); ml=[a-b for a,b in zip(ef,es)]
    sl=_ema(ml,g); return ml[-1], sl[-1], ml[-1]-sl[-1]

def _boll(c, p=20, k=2):
    if len(c)<p: x=c[-1]; return x,x,x
    r=c[-p:]; m=sum(r)/p; sd=(sum((v-m)**2 for v in r)/p)**0.5
    return m+k*sd, m, m-k*sd

def _atr(bars, p=14):
    if len(bars)<2: return 0.
    tr=[max(bars[i]["h"]-bars[i]["l"],
            abs(bars[i]["h"]-bars[i-1]["c"]),
            abs(bars[i]["l"]-bars[i-1]["c"])) for i in range(1,len(bars))]
    return sum(tr[-p:])/min(len(tr),p)

def _vwap(bars):
    cv=cp=0.; pd=None; v=0.
    for b in bars:
        d=datetime.fromisoformat(b["t"].replace("Z","+00:00")).astimezone(ET).date()
        if d!=pd: cv=cp=0.; pd=d
        tp=(b["h"]+b["l"]+b["c"])/3; cp+=tp*b["v"]; cv+=b["v"]
        v=cp/cv if cv else 0.
    return v

def _obs(bars):
    price=bars[-1]["c"]; bull,bear=[],[]
    for i in range(len(bars)-4):
        c=bars[i]; nxt=bars[i+1:i+4]
        if c["c"]<c["o"] and all(n["c"]>n["o"] for n in nxt) and nxt[-1]["c"]>c["o"]:
            bull.append({"hi":c["o"],"lo":c["c"]})
        if c["c"]>c["o"] and all(n["c"]<n["o"] for n in nxt) and nxt[-1]["c"]<c["o"]:
            bear.append({"hi":c["c"],"lo":c["o"]})
    ab=sorted([o for o in bull if o["hi"]<price+price*0.002],key=lambda x:price-x["hi"])
    ae=sorted([o for o in bear if o["lo"]>price-price*0.002],key=lambda x:x["lo"]-price)
    return ab[:3], ae[:3]

def _orb_for_date(bars, d):
    ob=[b for b in bars if (lambda dt: dt.date()==d and dtime(9,30)<=dt.time()<dtime(9,45))
        (datetime.fromisoformat(b["t"].replace("Z","+00:00")).astimezone(ET))]
    if not ob: return None, None
    return max(b["h"] for b in ob), min(b["l"] for b in ob)

def _tw(t):
    if dtime(9,30)<=t<dtime(9,45):  return "AVOID_OPEN",  False
    if dtime(9,45)<=t<dtime(11,30): return "PRIME",       True
    if dtime(11,30)<=t<dtime(13,0): return "LUNCH_CHOP",  False
    if dtime(13,0) <=t<dtime(15,30):return "AFTERNOON",   True
    if dtime(15,30)<=t<dtime(16,0): return "EOD_GAMMA",   False
    return "CLOSED", False


# ── Phase 1: Precompute features for every tradeable bar ──────────────────

def precompute_features(symbol, all_bars, window=120):
    """
    Walk every bar. Compute all raw signals ONCE.
    Returns list of feature dicts — one per tradeable bar position.
    Cached to disk so reruns are instant.
    """
    feat_path = os.path.join(CACHE_DIR, f"{symbol}_feats_{window}w.pkl")
    # Invalidate feature cache if bar cache is newer
    bars_path = os.path.join(CACHE_DIR, f"{symbol}_5Min_180d.pkl")
    if os.path.exists(feat_path) and os.path.exists(bars_path):
        if os.path.getmtime(feat_path) >= os.path.getmtime(bars_path):
            with open(feat_path, "rb") as f: feats = pickle.load(f)
            print(f"  {symbol}: {len(feats):,} features (cache)")
            return feats

    print(f"  {symbol}: precomputing features…", end="", flush=True)
    feats = []
    for i in range(window, len(all_bars)):
        bars   = all_bars[max(0, i-window):i+1]
        closes = [b["c"] for b in bars]
        e9v    = _ema(closes, 9); e21v = _ema(closes, 21)
        price  = closes[-1]; e9 = e9v[-1]; e21 = e21v[-1]
        vwap_v = _vwap(bars); atr_v = _atr(bars)
        if atr_v < 0.005: continue
        rsi_v  = _rsi(closes)
        mv,ms,mh = _macd(closes); bu,bm,bl = _boll(closes)
        vols   = [b["v"] for b in bars]
        avg_v  = sum(vols[:-1])/max(len(vols)-1,1)
        vol_r  = vols[-1]/avg_v if avg_v else 1.
        bull_ob, bear_ob = _obs(bars)
        cur_dt = datetime.fromisoformat(bars[-1]["t"].replace("Z","+00:00")).astimezone(ET)
        orh, orl = _orb_for_date(bars, cur_dt.date())
        ts, safe = _tw(cur_dt.time())
        if not safe: continue   # skip non-tradeable bars entirely

        ema_bull  = e9 > e21
        vwap_bull = price > vwap_v
        core_ok   = ema_bull == vwap_bull

        # ORB state
        orb_state = "INSIDE"
        if orh and orl:
            if price > orh:
                ext = (price-orh)/atr_v
                orb_state = ("ORB_FRESH" if ext<1.0 else "ORB_EXT" if ext<2.5 else "ORB_EXHAUST")
            elif price < orl:
                ext = (orl-price)/atr_v
                orb_state = ("ORD_FRESH" if ext<1.0 else "ORD_EXT" if ext<2.5 else "ORD_EXHAUST")

        # VWAP bounce distance
        vd_atr = abs(price-vwap_v)/atr_v

        # OB proximity (direction-aware signals stored separately)
        bull_ob_sig = "NONE"
        for ob in bull_ob[:2]:
            if ob["lo"]<=price<=ob["hi"]+atr_v*0.15: bull_ob_sig="ZONE"; break
            elif 0<(price-ob["hi"])<=atr_v*0.3:       bull_ob_sig="NEAR"; break

        bear_ob_sig = "NONE"
        for ob in bear_ob[:2]:
            if ob["lo"]-atr_v*0.15<=price<=ob["hi"]: bear_ob_sig="ZONE"; break
            elif 0<(ob["lo"]-price)<=atr_v*0.3:       bear_ob_sig="NEAR"; break

        # Layer 3 — confirmation points (direction-independent part)
        c3 = 0
        if (e9v[-1]-e9v[-4])/e9v[-4]*100 > 0.06 if len(e9v)>=4 else False: c3+=1
        elif (e9v[-1]-e9v[-4])/e9v[-4]*100 < -0.06 if len(e9v)>=4 else False: c3-=1
        if rsi_v>=60: c3+=1
        elif rsi_v<=40: c3-=1
        if rsi_v>78: c3-=1
        elif rsi_v<22: c3+=1
        if mh>0.001 and mv>ms: c3+=1
        elif mh<-0.001 and mv<ms: c3-=1
        bb_pct=(price-bl)/(bu-bl)*100 if bu!=bl else 50
        if price>bu: c3-=1
        elif price<bl: c3+=1
        elif bb_pct>65: c3+=1
        elif bb_pct<35: c3-=1
        if len(bars)>=12:
            r=bars[-12:]; hs=[b["h"] for b in r]; ls=[b["l"] for b in r]; m=len(hs)//2
            if hs[-1]>max(hs[:m]) and ls[-1]>min(ls[:m]): c3+=1
            elif hs[-1]<max(hs[:m]) and ls[-1]<min(ls[:m]): c3-=1

        feats.append({
            "bar_i":       i,
            "bar_ts":      cur_dt.timestamp(),
            "price":       price,
            "atr":         atr_v,
            "ts":          ts,
            "ema_bull":    ema_bull,
            "vwap_bull":   vwap_bull,
            "core_ok":     core_ok,
            "orb_state":   orb_state,
            "vd_atr":      vd_atr,
            "bull_ob_sig": bull_ob_sig,
            "bear_ob_sig": bear_ob_sig,
            "c3":          c3,
            "vol_r":       vol_r,
        })

    print(f" {len(feats):,} tradeable bar positions")
    with open(feat_path, "wb") as f: pickle.dump(feats, f)
    return feats


# ── Phase 2: Fast scoring ─────────────────────────────────────────────────

def score_feature(feat, p):
    """Apply param weights to a pre-computed feature. Pure arithmetic — very fast."""
    eb = feat["ema_bull"]; vb = feat["vwap_bull"]; co = feat["core_ok"]

    score = 0; setup = "TREND CONTINUATION"
    score += p["ema_pts"]      if eb else -p["ema_pts"]
    score += p["vwap_pos_pts"] if vb else -p["vwap_pos_pts"]

    orb = feat["orb_state"]
    if   orb == "ORB_FRESH":    setup="ORB BREAKOUT";  score += p["orb_fresh_pts"]
    elif orb == "ORD_FRESH":    setup="ORB BREAKDOWN"; score -= p["orb_fresh_pts"]
    elif orb == "ORB_EXT":      score += p["orb_ext_pts"]
    elif orb == "ORD_EXT":      score -= p["orb_ext_pts"]

    if feat["vd_atr"] <= p["vwap_bounce_atr"] and co:
        if eb and vb:      setup="VWAP BOUNCE"; score += p["vwap_bounce_pts"]
        elif not eb and not vb: setup="VWAP BOUNCE"; score -= p["vwap_bounce_pts"]

    bs = feat["bull_ob_sig"]; be2 = feat["bear_ob_sig"]
    if   bs=="ZONE": score += p["ob_zone_pts"]
    elif bs=="NEAR": score += p["ob_near_pts"]
    if   be2=="ZONE": score -= p["ob_zone_pts"]
    elif be2=="NEAR": score -= p["ob_near_pts"]

    score += feat["c3"]
    if feat["vol_r"] >= 2.0: score += 1 if score > 0 else -1

    sig = "CALLS" if score>=3 else "PUTS" if score<=-3 else "WAIT"
    if not p.get("allow_afternoon", True) and feat["ts"]=="AFTERNOON": sig="WAIT"
    if p.get("require_specific_setup", False) and setup=="TREND CONTINUATION": sig="WAIT"

    return sig, score, setup, co


# ── Trade simulation (BE stop) ────────────────────────────────────────────

def simulate_trade(all_bars, bar_i, direction, entry_price, atr, max_bars=36):
    t1=entry_price+atr*0.5 if direction=="CALLS" else entry_price-atr*0.5
    t2=entry_price+atr     if direction=="CALLS" else entry_price-atr
    t3=entry_price+atr*2   if direction=="CALLS" else entry_price-atr*2
    stop=entry_price-atr   if direction=="CALLS" else entry_price+atr
    entry_date=datetime.fromisoformat(
        all_bars[bar_i]["t"].replace("Z","+00:00")).astimezone(ET).date()

    be=False; exit_p=entry_price; exit_r="timeout"; bh=0
    for j in range(1, max_bars+1):
        i2=bar_i+j
        if i2>=len(all_bars): exit_p=all_bars[i2-1]["c"]; exit_r="eod"; bh=j-1; break
        b=all_bars[i2]
        bd=datetime.fromisoformat(b["t"].replace("Z","+00:00")).astimezone(ET)
        if bd.date()!=entry_date: exit_p=all_bars[i2-1]["c"]; exit_r="eod"; bh=j-1; break
        sp=entry_price if be else stop
        if direction=="CALLS" and b["l"]<=sp: exit_p=sp; exit_r="be_stop" if be else "stop"; bh=j; break
        if direction=="PUTS"  and b["h"]>=sp: exit_p=sp; exit_r="be_stop" if be else "stop"; bh=j; break
        if direction=="CALLS":
            if not be  and b["h"]>=t1: be=True
            if b["h"]>=t3: exit_p=t3; exit_r="T3"; bh=j; break
            if b["h"]>=t2: exit_p=t2; exit_r="T2"; bh=j; break
        else:
            if not be  and b["l"]<=t1: be=True
            if b["l"]<=t3: exit_p=t3; exit_r="T3"; bh=j; break
            if b["l"]<=t2: exit_p=t2; exit_r="T2"; bh=j; break
        bh=j
    else:
        last=min(bar_i+max_bars, len(all_bars)-1)
        exit_p=all_bars[last]["c"]; exit_r="timeout"; bh=max_bars

    move=(exit_p-entry_price) if direction=="CALLS" else (entry_price-exit_p)
    return {"move_atr": move/atr if atr else 0, "win": move>0,
            "bh": bh, "exit_r": exit_r}


# ── Fast backtest using pre-computed features ─────────────────────────────

def run_fast(feats_by_sym, bars_by_sym, params, start_ts, end_ts, min_score=6):
    """
    Score pre-computed features with `params`, simulate trades.
    Only considers features within [start_ts, end_ts].
    Returns metrics dict.
    """
    trades = []
    for sym, feats in feats_by_sym.items():
        all_bars = bars_by_sym[sym]
        cooldown = 0
        # Filter features to date range (fast: just compare timestamps)
        window_feats = [f for f in feats if start_ts <= f["bar_ts"] <= end_ts]
        for feat in window_feats:
            if cooldown > 0:
                cooldown -= 1
                continue
            sig, score, setup, core_ok = score_feature(feat, params)
            if sig=="WAIT" or abs(score)<min_score or not core_ok:
                continue
            out = simulate_trade(all_bars, feat["bar_i"], sig, feat["price"], feat["atr"])
            out["setup"] = setup
            trades.append(out)
            cooldown = out["bh"] + 5

    if not trades:
        return {"pf": 0., "n": 0, "expectancy": 0., "win_rate": 0.}
    wins  = [t for t in trades if t["win"]]
    gw    = sum(t["move_atr"] for t in wins)
    gl    = abs(sum(t["move_atr"] for t in trades if not t["win"]))
    pf    = gw/gl if gl else (float("inf") if gw>0 else 0.)
    exp   = (gw-gl)/len(trades)
    return {"pf": round(pf,4), "n": len(trades),
            "expectancy": round(exp,4), "win_rate": round(len(wins)/len(trades),4)}


# ── Grid search ───────────────────────────────────────────────────────────

def grid_search(feats_by_sym, bars_by_sym, train_start_ts, train_end_ts):
    keys   = list(PARAM_GRID.keys())
    combos = list(itertools.product(*PARAM_GRID.values()))
    total  = len(combos)
    results = []

    print(f"\n  Grid search: {total} combinations…")
    t0 = time.time()
    for idx, combo in enumerate(combos):
        p = {**FIXED_PARAMS, **dict(zip(keys, combo))}
        m = run_fast(feats_by_sym, bars_by_sym, p, train_start_ts, train_end_ts)
        if m["n"] >= MIN_TRAIN_TRADES:
            results.append((m, p))
        if (idx+1) % 50 == 0 or idx == total-1:
            elapsed = time.time()-t0
            eta = elapsed/(idx+1)*(total-idx-1)
            print(f"  [{idx+1:>4}/{total}]  {len(results)} valid  "
                  f"elapsed {elapsed:.0f}s  ETA {eta:.0f}s", end="\r", flush=True)

    print(f"\n  Done in {time.time()-t0:.1f}s.  {len(results)} valid combinations.")
    results.sort(key=lambda x: (x[0]["pf"], x[0]["expectancy"]), reverse=True)
    return results


# ── Reporting ─────────────────────────────────────────────────────────────

def print_report(baseline_m, best_m, best_p, test_m):
    sep = "═"*62
    def row(lbl, bv, nv):
        a = "▲" if nv>bv else ("▼" if nv<bv else "─")
        return f"  {lbl:<24} {bv:>8.4f}  →  {nv:>8.4f}  {a}"

    print(f"\n{sep}\n  OPTIMIZATION RESULTS\n{sep}")
    print(f"\n  {'Metric':<24} {'Baseline':>8}     {'Best':>8}")
    print(f"  {'─'*54}")
    print(row("Profit Factor",     baseline_m["pf"],         best_m["pf"]))
    print(row("Expectancy/trade",  baseline_m["expectancy"], best_m["expectancy"]))
    print(row("Win Rate",          baseline_m["win_rate"],   best_m["win_rate"]))
    print(f"  {'Trade Count':<24} {baseline_m['n']:>8}     {best_m['n']:>8}")

    print(f"\n  Best parameters:")
    defaults = {**FIXED_PARAMS, "vwap_bounce_pts":2,"orb_fresh_pts":2,"ob_zone_pts":2,
                "allow_afternoon":True,"require_specific_setup":False,"vwap_bounce_atr":0.35}
    for k in PARAM_GRID:
        old = defaults.get(k, "—"); new = best_p[k]
        tag = "  ← changed" if new != old else ""
        print(f"    {k:<30} {str(old):<8} → {str(new)}{tag}")

    print(f"\n  Validation (held-out test set):")
    print(f"    PF {test_m['pf']:.4f}  |  exp {test_m['expectancy']:+.4f}  "
          f"|  WR {test_m['win_rate']:.1%}  |  n={test_m['n']}")

    if test_m["pf"] >= best_m["pf"]*0.85 and test_m["pf"] >= 1.0:
        verdict = "✅  Validates well — params generalize to unseen data"
    elif test_m["pf"] >= 1.0:
        verdict = "⚠️   Slightly overfit but still profitable on test set"
    else:
        verdict = "❌  Overfitting — test PF < 1.0, keeping current config"
    print(f"\n  {verdict}\n{sep}")


# ── Write best config ─────────────────────────────────────────────────────

def write_config(best_params, baseline_m, best_m, test_m):
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scanner_config.json")
    try:
        with open(cfg_path) as f: existing = json.load(f)
    except Exception: existing = {}
    existing.update({
        "_comment":             "Auto-updated by optimizer.py",
        "_last_optimized":      datetime.now(ET).strftime("%Y-%m-%d %H:%M ET"),
        "_profit_factor_train": best_m["pf"],
        "_profit_factor_test":  test_m["pf"],
        "_trade_count_train":   best_m["n"],
        "_trade_count_test":    test_m["n"],
    })
    for k in list(PARAM_GRID.keys()) + list(FIXED_PARAMS.keys()):
        existing[k] = best_params[k]
    with open(cfg_path, "w") as f: json.dump(existing, f, indent=2)
    print(f"\n  ✅  scanner_config.json updated.")
    print(f"      Restart (or reload) the Flask server to apply new strategy params.")


def get_baseline_params():
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scanner_config.json")
    p = {**FIXED_PARAMS, "vwap_bounce_pts":2,"orb_fresh_pts":2,"ob_zone_pts":2,
         "allow_afternoon":True,"require_specific_setup":False,"vwap_bounce_atr":0.35}
    try:
        with open(cfg_path) as f: loaded = json.load(f)
        p.update({k:v for k,v in loaded.items() if not k.startswith("_")})
    except Exception: pass
    return p


# ── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols",  nargs="+", default=["SPY","QQQ","TSLA"])
    parser.add_argument("--days",     type=int,  default=180)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    TRAIN_FRAC = 0.67
    n_combos   = len(list(itertools.product(*PARAM_GRID.values())))

    sep = "═"*62
    print(f"\n{sep}\n  0DTE STRATEGY OPTIMIZER\n"
          f"  Symbols : {', '.join(args.symbols)}\n"
          f"  Days    : {args.days}  (train {int(args.days*TRAIN_FRAC)}d / test {args.days-int(args.days*TRAIN_FRAC)}d)\n"
          f"  Grid    : {n_combos} combinations\n{sep}")

    # 1. Fetch bars
    print("\n  Fetching bars…")
    bars_by_sym = {}
    for sym in args.symbols:
        b = fetch_bars(sym, "5Min", args.days, force=args.no_cache)
        if b: bars_by_sym[sym] = b
    if not bars_by_sym: print("  No bars. Check API keys."); sys.exit(1)

    # 2. Precompute features (cached)
    print("\n  Precomputing features (runs once, then cached)…")
    feats_by_sym = {}
    for sym, bars in bars_by_sym.items():
        feats_by_sym[sym] = precompute_features(sym, bars)

    # 3. Date splits as Unix timestamps
    now   = datetime.now(ET)
    start = now - timedelta(days=args.days)
    split = start + timedelta(days=int(args.days * TRAIN_FRAC))
    train_start_ts = start.timestamp()
    train_end_ts   = split.timestamp()
    test_start_ts  = (split + timedelta(minutes=5)).timestamp()
    test_end_ts    = now.timestamp()

    # 4. Measure baseline
    print("\n  Measuring baseline…")
    bp = get_baseline_params()
    bm = run_fast(feats_by_sym, bars_by_sym, bp, train_start_ts, train_end_ts)
    print(f"  Baseline — PF: {bm['pf']:.4f}  n: {bm['n']}  exp: {bm['expectancy']:+.4f}")

    # 5. Grid search on train
    results = grid_search(feats_by_sym, bars_by_sym, train_start_ts, train_end_ts)
    if not results: print("  No valid combos. Try --days 180+"); sys.exit(1)

    best_m, best_p = results[0]

    print(f"\n  Top 5 (train set):")
    print(f"  {'#':<3} {'PF':>7}  {'Exp':>8}  {'WR':>6}  {'N':>5}  Key params")
    print(f"  {'─'*58}")
    for rank, (m, p) in enumerate(results[:5], 1):
        kp = (f"bounce={p['vwap_bounce_pts']} orb={p['orb_fresh_pts']} "
              f"ob={p['ob_zone_pts']} aftn={'Y' if p['allow_afternoon'] else 'N'} "
              f"setup={'Y' if p['require_specific_setup'] else 'N'} vatr={p['vwap_bounce_atr']}")
        print(f"  {rank:<3} {m['pf']:>7.4f}  {m['expectancy']:>+8.4f}  "
              f"{m['win_rate']:>5.1%}  {m['n']:>5}  {kp}")

    # 6. Validate winner on test set
    print(f"\n  Validating on test set ({int(args.days*(1-TRAIN_FRAC))} days)…")
    test_m = run_fast(feats_by_sym, bars_by_sym, best_p, test_start_ts, test_end_ts)
    print(f"  Test — PF: {test_m['pf']:.4f}  n: {test_m['n']}  exp: {test_m['expectancy']:+.4f}")

    # 7. Report
    print_report(bm, best_m, best_p, test_m)

    # 8. Write config if winner beats baseline and validates
    improved   = best_m["pf"] > bm["pf"] * 1.02
    validates  = test_m["pf"] >= 1.0 and test_m["n"] >= 10
    if improved and validates:
        write_config(best_p, bm, best_m, test_m)
    elif not improved:
        print(f"\n  Current config already near-optimal (baseline PF {bm['pf']:.4f}). No update.")
    else:
        print(f"\n  ⚠  Test set didn't validate (PF {test_m['pf']:.4f}). Keeping current config.")
