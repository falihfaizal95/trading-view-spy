#!/usr/bin/env python3
"""Flask server — serves the live scanner dashboard."""
import os
import json
import traceback
from groq import Groq
from flask import Flask, jsonify, render_template, request
from scanner import analyze
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__)

VALID_TIMEFRAMES = {"1Min", "3Min", "5Min", "15Min", "1Hour"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/signal")
def signal():
    symbol    = request.args.get("symbol", "SPY").upper().strip()
    timeframe = request.args.get("timeframe", "5Min")
    if not symbol.isalpha() or len(symbol) > 5:
        return jsonify({"error": "Invalid symbol"}), 400
    if timeframe not in VALID_TIMEFRAMES:
        return jsonify({"error": f"Invalid timeframe. Use one of: {', '.join(sorted(VALID_TIMEFRAMES))}"}), 400
    try:
        data = analyze(symbol, timeframe=timeframe)
        return jsonify(data)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


def _build_system_prompt(ctx: dict, trade) -> str:
    ind = ctx.get("indicators", {})
    kl  = ctx.get("key_levels", {})
    reasons = ctx.get("reasons", [])

    analysis_lines = []
    for r in reasons:
        icon = "▲" if r["tag"] == "bull" else ("▼" if r["tag"] == "bear" else "─")
        pts  = f" ({r['pts']:+d})" if r.get("pts") else ""
        analysis_lines.append(f"  {icon} {r['text']}{pts}")

    trade_block = "None"
    if trade:
        direction   = trade.get("direction", "?")
        entry_price = trade.get("entryPrice", 0)
        entry_time  = trade.get("entryTime", "?")
        current     = ctx.get("price", 0)
        atr         = ind.get("atr", 0)
        move        = current - entry_price if direction == "CALLS" else entry_price - current
        pct         = (move / entry_price * 100) if entry_price else 0
        t1 = entry_price + atr * 0.5  if direction == "CALLS" else entry_price - atr * 0.5
        t2 = entry_price + atr        if direction == "CALLS" else entry_price - atr
        t3 = entry_price + atr * 2    if direction == "CALLS" else entry_price - atr * 2
        trade_block = (
            f"Direction: {direction} | Entry: ${entry_price:.2f} | Now: ${current:.2f} | "
            f"Move: {pct:+.2f}% | Targets: T1=${t1:.2f} T2=${t2:.2f} T3={t3:.2f}"
        )

    pivots_str = ""
    if kl.get("pivots"):
        pivots_str = "  Pivots: " + " ".join(f"{k}=${v}" for k, v in kl["pivots"].items())

    score     = ctx.get('score') or 0
    e9_slope  = ind.get('e9_slope') or 0.0
    macd_hist = ind.get('macd_hist') or 0.0

    return f"""You are a live 0DTE options trading assistant. You have real-time market data in front of you.

═══ LIVE DATA ═══
Symbol    : {ctx.get('symbol')}  @  ${ctx.get('price')}
Signal    : {ctx.get('signal')}  |  Score: {score:+d}  |  Confidence: {ctx.get('confidence')}
Time      : {ctx.get('timestamp')}  [{ctx.get('time_status')}]
Time note : {ctx.get('time_msg')}
Market    : {'OPEN' if ctx.get('market_open') else 'CLOSED'}
Chop      : {'YES — ' + ctx.get('chop_msg','') if ctx.get('is_choppy') else 'No — ' + ctx.get('chop_msg','')}
Size rec  : {ctx.get('position_size')} ({ctx.get('size_pct')}%) — {ctx.get('size_reason')}

═══ INDICATORS ═══
EMA9={ind.get('e9')}  EMA21={ind.get('e21')}  Slope={e9_slope:+.3f}%
RSI={ind.get('rsi')}  VWAP=${ind.get('vwap')}  ATR={ind.get('atr')}
MACD={ind.get('macd')}  Signal={ind.get('macd_signal')}  Hist={macd_hist:+.4f}
BB: {ind.get('bb_lower')}─{ind.get('bb_mid')}─{ind.get('bb_upper')}
Volume={ind.get('vol_ratio')}x avg

═══ KEY LEVELS ═══
Prev Day: H=${kl.get('prev_day',{}).get('high','?')} L=${kl.get('prev_day',{}).get('low','?')} C=${kl.get('prev_day',{}).get('close','?')}
{pivots_str}
Swing Highs: {kl.get('swing_highs',[])}
Swing Lows:  {kl.get('swing_lows',[])}

═══ ANALYSIS ═══
{chr(10).join(analysis_lines)}

═══ ACTIVE TRADE ═══
{trade_block}

═══ YOUR ROLE ═══
You trade 0DTE {ctx.get('symbol')} options (calls/puts). Be direct and concise — 2-4 sentences max.
When asked about holding/exiting, refer to the live data above. No disclaimers. No hedging.
If the user asks about a trade they're in, check: Is VWAP still on their side? Is score still supporting direction? Did they hit an ATR target?
Time awareness: avoid entries 9:30-9:45 (opening), 11:30-1pm (lunch chop), after 3:30pm (gamma risk on 0DTE).
"""


@app.route("/api/mtf")
def mtf():
    """Return signal summary for 1m, 5m, 15m simultaneously — for MTF confluence panel."""
    symbol = request.args.get("symbol", "SPY").upper().strip()
    if not symbol.isalpha() or len(symbol) > 5:
        return jsonify({"error": "Invalid symbol"}), 400

    TFS = ["1Min", "5Min", "15Min", "1Hour"]
    result = {}
    for tf in TFS:
        try:
            d = analyze(symbol, timeframe=tf)
            result[tf] = {
                "signal":     d.get("signal", "WAIT"),
                "score":      d.get("score", 0),
                "confidence": d.get("confidence", "WEAK"),
                "error":      d.get("error"),
            }
        except Exception as e:
            result[tf] = {"signal": "ERR", "score": 0, "confidence": "—", "error": str(e)}

    # Compute alignment across all timeframes
    valid = [tf for tf in TFS if not result[tf].get("error")]
    signals = [result[tf]["signal"] for tf in valid]
    bull = sum(1 for s in signals if s == "CALLS")
    bear = sum(1 for s in signals if s == "PUTS")
    n    = len(signals)

    if n == 0:
        alignment = "MIXED"
    elif bull == n:
        alignment = "ALL CALLS"
    elif bear == n:
        alignment = "ALL PUTS"
    elif bull >= n - 1:
        alignment = "MOSTLY CALLS"   # 3 of 4 agree
    elif bear >= n - 1:
        alignment = "MOSTLY PUTS"
    else:
        alignment = "MIXED"

    # 1h is the highest-TF bias — flag counter-trend entries
    htf_signal = result.get("1Hour", {}).get("signal", "WAIT")

    return jsonify({"timeframes": result, "alignment": alignment, "htf_signal": htf_signal})


@app.route("/api/chat", methods=["POST"])
def chat():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return jsonify({"error": "GROQ_API_KEY not set in .env"}), 500

    body    = request.json or {}
    message = (body.get("message") or "").strip()
    context = body.get("context") or {}
    trade   = body.get("trade")
    history = body.get("history") or []   # [{role, content}, ...]

    if not message:
        return jsonify({"error": "Empty message"}), 400

    system = _build_system_prompt(context, trade)

    # Keep last 8 turns of history to avoid token bloat
    trimmed = history[-8:]
    messages = trimmed + [{"role": "user", "content": message}]

    try:
        client   = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model      = "llama-3.3-70b-versatile",
            max_tokens = 400,
            messages   = [{"role": "system", "content": system}] + messages,
        )
        reply = response.choices[0].message.content
        return jsonify({"reply": reply})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n  Options Scanner running at http://localhost:5000\n")
    app.run(debug=False, port=5000)
