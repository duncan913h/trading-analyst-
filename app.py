import math

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Trading-Analyst", page_icon="📈", layout="wide")

DEFAULT_LIST = ("AAPL, MSFT, NVDA, TSLA, SPY, QQQ, AMZN, GOOGL, META, AMD, "
                "SAP.DE, SIE.DE, BTC-USD, ETH-USD, SOL-USD")


# ---------------- Indikatoren ----------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - pc).abs(),
                    (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


@st.cache_data(ttl=300, show_spinner=False)
def load(symbol, interval, period):
    df = yf.download(symbol, period=period, interval=interval,
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


# ---------------- Analyse ----------------
def analyze(df):
    """Score von -5 (stark bärisch) bis +5 (stark bullisch) für die letzte Kerze."""
    if len(df) < 60:
        return None
    c = df["Close"]
    price = float(c.iloc[-1])
    e9, e21, e50 = ema(c, 9), ema(c, 21), ema(c, 50)
    macd = ema(c, 12) - ema(c, 26)
    hist = macd - ema(macd, 9)
    r = float(rsi(c).iloc[-1])
    a = float(atr(df).iloc[-1])
    vol_ratio = float((df["Volume"] / df["Volume"].rolling(20).mean()).iloc[-1])

    score, why = 0, []
    if e9.iloc[-1] > e21.iloc[-1]:
        score += 1; why.append("Trend kurzfristig aufwärts")
    else:
        score -= 1; why.append("Trend kurzfristig abwärts")
    if price > e50.iloc[-1]:
        score += 1; why.append("über EMA50")
    else:
        score -= 1; why.append("unter EMA50")
    if hist.iloc[-1] > 0 and hist.iloc[-1] > hist.iloc[-2]:
        score += 1; why.append("MACD steigt")
    elif hist.iloc[-1] < 0 and hist.iloc[-1] < hist.iloc[-2]:
        score -= 1; why.append("MACD fällt")
    if r > 70:
        score -= 1; why.append(f"RSI {r:.0f} überkauft")
    elif 45 <= r <= 65:
        score += 1; why.append(f"RSI {r:.0f} gesund")
    else:
        why.append(f"RSI {r:.0f}")
    if vol_ratio > 1.3:
        up = price > float(c.iloc[-2])
        score += 1 if up else -1
        why.append("hohes Volumen " + ("bei Anstieg" if up else "bei Rückgang"))

    signal = "KAUFEN" if score >= 3 else "VERKAUFEN" if score <= -3 else "ABWARTEN"
    return {"price": price, "atr": a, "score": score, "signal": signal,
            "why": "; ".join(why)}


def trade_plan(res, symbol, account, risk, atr_stop, atr_target):
    p, a = res["price"], res["atr"]
    stop, target = p - atr_stop * a, p + atr_target * a
    qty = (account * risk) / (p - stop) if p > stop else 0
    qty = round(qty, 4) if symbol.endswith("-USD") else math.floor(qty)
    return stop, target, qty


def check_position(entry, stop, res, atr_trail):
    p = res["price"]
    new_stop = max(stop or -math.inf, p - atr_trail * res["atr"])
    pnl = (p / entry - 1) * 100
    if p <= new_stop:
        return f"🔴 VERKAUFEN – Stop erreicht, {pnl:+.1f}%", new_stop
    if res["score"] <= -2:
        return f"🔴 VERKAUFEN – Trend dreht, {pnl:+.1f}%", new_stop
    return f"🟢 HALTEN – Stop nachziehen, {pnl:+.1f}%", new_stop


ICON = {"KAUFEN": "🟢 KAUFEN", "VERKAUFEN": "🔴 VERKAUFEN", "ABWARTEN": "⚪ Abwarten"}


# ---------------- Backtest ----------------
def bt_symbol(df, atr_stop, atr_target, max_hold=10, fee=0.001):
    O, H, L, C = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    trades, pos, pending = [], None, None

    def close_trade(exit_p):
        risk = pos["entry"] - pos["stop"]
        ret = (exit_p - pos["entry"]) / pos["entry"] - 2 * fee
        trades.append(ret * pos["entry"] / risk)

    for i in range(60, len(df)):
        res = analyze(df.iloc[max(0, i - 249): i + 1])
        if pending is not None and pos is None:
            pos = {"entry": O[i], "stop": O[i] - atr_stop * pending,
                   "target": O[i] + atr_target * pending, "i": i}
            pending = None
        if pos is not None:
            exit_p = None
            if O[i] <= pos["stop"]:
                exit_p = O[i]
            elif L[i] <= pos["stop"]:
                exit_p = pos["stop"]
            elif H[i] >= pos["target"]:
                exit_p = max(O[i], pos["target"])
            elif res and res["score"] <= -2:
                exit_p = C[i]
            elif i - pos["i"] >= max_hold:
                exit_p = C[i]
            if exit_p is not None:
                close_trade(exit_p)
                pos = None
        if pos is None and pending is None and res and res["signal"] == "KAUFEN":
            pending = res["atr"]
    if pos is not None:
        close_trade(C[-1])
    return trades, (C[-1] / C[60] - 1) * 100


# ---- UI ----
st.title("📈 Trading-Analyst")
st.caption("Kurzfristige Signale für Aktien, ETFs und Krypto. Analysehilfe, "
           "keine Anlageberatung.")

with st.sidebar:
    st.header("Einstellungen")
    raw = st.text_area("Watchlist (Kürzel mit Komma)", DEFAULT_LIST, height=140,
                       help="Kürzel wie bei Yahoo Finance. Deutsche Aktien: .DE, Krypto: -USD")
    symbols = list(dict.fromkeys(s.strip().upper() for s in raw.replace("\n", ",").split(",")
                                 if s.strip()))
    interval = st.selectbox("Intervall", ["1d", "1h"], help="1d = Tageskerzen, 1h = Stundenkerzen")
    account = st.number_input("Kontogröße", min_value=100.0, value=10000.0, step=500.0)
    risk = st.slider("Risiko pro Trade (%)", 0.25, 3.0, 1.0, 0.25) / 100
    atr_stop = st.slider("Stop-Loss (x ATR)", 0.5, 4.0, 1.5, 0.5)
    atr_target = st.slider("Kursziel (x ATR)", 1.0, 8.0, 3.0, 0.5)
    atr_trail = st.slider("Trailing-Stop (x ATR)", 1.0, 5.0, 2.0, 0.5)
    st.caption(f"{len(symbols)} Werte in der Liste")

period = "1y" if interval == "1d" else "60d"

with st.expander("📂 Meine offenen Positionen"):
    st.caption("Trage hier ein, was du gekauft hast. Die App sagt dir dann, wann du verkaufen "
               "solltest. Die Einträge gehen verloren, wenn du die Seite neu lädst.")
    pos_df = st.data_editor(
        pd.DataFrame({"Symbol": pd.Series(dtype="str"),
                      "Einstieg": pd.Series(dtype="float"),
                      "Stop (optional)": pd.Series(dtype="float")}),
        num_rows="dynamic", key="positions")

tab1, tab2, tab3 = st.tabs(["Analyse", "Chart", "Backtest"])

# ---- Analyse ----
with tab1:
    if st.button("🔍 Analyse starten", type="primary"):
        rows, results = [], {}
        bar = st.progress(0.0, text="Lade Kurse …")
        for k, sym in enumerate(symbols):
            bar.progress((k + 1) / len(symbols), text=f"{sym} …")
            try:
                res = analyze(load(sym, interval, period))
            except Exception:
                res = None
            if not res:
                continue
            results[sym] = res
            stop, target, qty = (trade_plan(res, sym, account, risk, atr_stop, atr_target)
                                 if res["signal"] == "KAUFEN" else (None, None, None))
            rows.append({"Symbol": sym, "Kurs": round(res["price"], 2), "Score": res["score"],
                         "Signal": ICON[res["signal"]],
                         "Stop": None if stop is None else round(stop, 2),
                         "Ziel": None if target is None else round(target, 2),
                         "Menge": qty, "Gründe": res["why"]})
        bar.empty()
        pos_rows = []
        for _, p in pos_df.dropna(subset=["Symbol", "Einstieg"]).iterrows():
            sym = str(p["Symbol"]).strip().upper()
            try:
                res = results.get(sym) or analyze(load(sym, interval, period))
                if res and p["Einstieg"] > 0:
                    stop_in = p.get("Stop (optional)")
                    stop_in = None if pd.isna(stop_in) or stop_in <= 0 else float(stop_in)
                    action, new_stop = check_position(float(p["Einstieg"]), stop_in, res, atr_trail)
                    pos_rows.append({"Symbol": sym, "Kurs": round(res["price"], 2),
                                     "Aktion": action, "Neuer Stop": round(new_stop, 2)})
            except Exception:
                pass
        st.session_state["analysis"] = (
            pd.DataFrame(rows).sort_values("Score", ascending=False) if rows else pd.DataFrame(),
            pd.DataFrame(pos_rows))

    if "analysis" in st.session_state:
        table, pos_table = st.session_state["analysis"]
        if not pos_table.empty:
            st.subheader("Deine Positionen")
            st.dataframe(pos_table, hide_index=True)
        if table.empty:
            st.warning("Keine Daten geladen. Kürzel prüfen oder später erneut versuchen.")
        else:
            buys = table[table["Signal"].str.contains("KAUFEN")]
            st.subheader(f"Ergebnis ({len(buys)} Kaufsignale)")
            st.dataframe(table, hide_index=True)
            with st.expander("Wie lese ich das?"):
                st.markdown(
                    "- **Score**: -5 bis +5, je höher desto stärker der Aufwärtstrend\n"
                    "- **Stop**: hier aussteigen, wenn es falsch läuft\n"
                    "- **Ziel**: hier Gewinn mitnehmen\n"
                    "- **Menge**: so viele Stück, dass du beim Stop nur dein eingestelltes "
                    "Risiko verlierst")

# ---- Chart ----
with tab2:
    if symbols:
        sym = st.selectbox("Wert", symbols)
        try:
            d = load(sym, "1d", "1y")
            st.line_chart(pd.DataFrame({"Kurs": d["Close"], "EMA9": ema(d["Close"], 9),
                                        "EMA21": ema(d["Close"], 21),
                                        "EMA50": ema(d["Close"], 50)}))
        except Exception as e:
            st.error(f"Keine Daten: {e}")

# ---- Backtest ----
with tab3:
    st.caption("Spielt 2 Jahre Tageskurse durch: Einstieg am Tag nach dem Kaufsignal, "
               "Ausstieg bei Stop, Ziel, Trendumkehr oder nach 10 Tagen. Gebühr 0,1 % pro Seite.")
    if st.button("▶️ Backtest starten"):
        rows, allR = [], []
        bar = st.progress(0.0, text="Rechne …")
        for k, sym in enumerate(symbols):
            bar.progress((k + 1) / len(symbols), text=f"{sym} …")
            try:
                df = load(sym, "1d", "2y")
                if len(df) < 120:
                    continue
                R, bh = bt_symbol(df, atr_stop, atr_target)
            except Exception:
                continue
            allR += R
            if R:
                rows.append({"Symbol": sym, "Trades": len(R),
                             "Treffer %": round(100 * sum(r > 0 for r in R) / len(R)),
                             "Ø R": round(float(np.mean(R)), 2),
                             "Summe R": round(sum(R), 1), "Buy&Hold %": round(bh)})
        bar.empty()
        st.session_state["backtest"] = (pd.DataFrame(rows), allR)

    if "backtest" in st.session_state:
        table, allR = st.session_state["backtest"]
        if not allR:
            st.warning("Keine Trades im Testzeitraum.")
        else:
            exp = float(np.mean(allR))
            c1, c2, c3 = st.columns(3)
            c1.metric("Trades", len(allR))
            c2.metric("Treffer", f"{100 * sum(r > 0 for r in allR) / len(allR):.0f} %")
            c3.metric("Ø pro Trade", f"{exp:+.2f} R")
            st.metric(f"≈ Effekt aufs Konto bei {risk * 100:.2f} % Risiko",
                      f"{sum(allR) * risk * 100:+.1f} %")
            if exp > 0.1:
                st.success("Vorteil erkennbar – aber Vergangenheit ist keine Garantie.")
            else:
                st.error("Kein klarer Vorteil – Signale nicht blind nutzen.")
            st.dataframe(table.sort_values("Summe R", ascending=False),
                         hide_index=True)
            st.caption("R = dein Risiko pro Trade (Abstand Einstieg bis Stop). "
                       "+1 R = so viel Gewinn, wie du riskiert hast.")
