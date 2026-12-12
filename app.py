# NiftyPulse - Risk dashboard (Random Forest + DNN + LSTM)
# Run it with:   streamlit run app.py

import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
import market_ui as ui

st.set_page_config(page_title="NiftyPulse", page_icon="📈", layout="wide")

# ---------- Easy names and one-line meanings for each feature ----------
NAMES = {
    "Vol_20": "20-day volatility", "Vol_5": "5-day volatility",
    "Range": "Intraday range", "MA_Ratio": "Price / 20-day SMA",
    "RSI": "Relative strength index", "Return": "Today's move",
    "Return_lag1": "Yesterday's move", "Return_lag2": "Move 2 days ago",
    "P/E": "Price / earnings", "P/B": "Price / book",
    "Div Yield": "Dividend yield",
}
MEANING = {
    "Vol_20": "How much the price jumped up and down over the last 20 days. Past volatility is an input, not a guarantee of future volatility.",
    "Vol_5": "Same idea, but only the last 5 days. Shows very recent nervousness.",
    "Range": "Gap between today's highest and lowest price. A big gap means a nervous day.",
    "MA_Ratio": "Is today's price above (>1) or below (<1) its usual level of the last 20 days?",
    "RSI": "Score from 0 to 100. Above 70 = rose too fast, below 30 = fell too fast.",
    "Return": "How much Nifty went up or down today, in %.",
    "Return_lag1": "How much Nifty moved yesterday, in %.",
    "Return_lag2": "How much Nifty moved 2 days ago, in %.",
    "P/E": "Market price compared to company profits. Higher = market is more expensive.",
    "P/B": "Market price compared to what companies own. Higher = more expensive.",
    "Div Yield": "Cash companies pay to shareholders, as % of price.",
}


def value_text(feature, value):
    """Show today's value in a readable way."""
    if feature in ["Vol_20", "Vol_5", "Range", "Div Yield"]:
        return f"today: {value:.2f}%"
    if feature.startswith("Return"):
        return f"{value:+.2f}%"
    return f"today: {value:.2f}"

# ---------- Presentation layer ----------
from pathlib import Path
st.markdown('<style>' + (Path(__file__).parent / 'assets' / 'style.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)


def style_chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1", family="Arial"),
                      colorway=["#38BDF8", "#A78BFA", "#34D399"], hoverlabel=dict(bgcolor="#17243A"))
    fig.update_xaxes(gridcolor="#23334A", zerolinecolor="#23334A")
    fig.update_yaxes(gridcolor="#23334A", zerolinecolor="#23334A")
    return fig


# ---------- 1. Load the saved model ----------
@st.cache_resource
def load_model():
    return joblib.load("niftypulse_model.pkl")


# DNN model (Part B of the notebook). Returns None if file or TensorFlow is missing.
@st.cache_resource
def load_dnn():
    try:
        from tensorflow import keras
        return keras.models.load_model("niftypulse_dnn.keras")
    except Exception:
        return None


@st.cache_resource
def load_lstm():
    try:
        from tensorflow import keras
        return keras.models.load_model("niftypulse_lstm.keras")
    except Exception:
        return None


# Test-set results from the notebook (Part A, B, C)
RESULTS = pd.DataFrame({
    "Model":     ["Baseline", "Tuned Random Forest", "Basic DNN", "Optimized DNN", "L2 DNN", "LSTM"],
    "Accuracy":  [0.668, 0.738, 0.735, 0.728, 0.747, 0.742],
    "Precision": [0.000, 0.641, 0.593, 0.587, 0.622, 0.629],
    "Recall":    [0.000, 0.484, 0.643, 0.613, 0.608, 0.544],
    "F1-Score":  [0.000, 0.551, 0.617, 0.600, 0.615, 0.583],
    "AUC":       [None, 0.769, 0.788, 0.768, 0.766, 0.786],
})
WINDOW = 10   # LSTM looks at the last 10 days


def card(title, prob, cut):
    """Small coloured card for one model's prediction."""
    high = prob >= cut
    color = "#FB7185" if high else "#34D399"
    return (f'<div class="card" style="border-top-color:{color}"><h4>{title}</h4>'
            f'<div class="v" style="color:{color}">{"HIGH RISK" if high else "LOW RISK"}</div>'
            f'<div class="s">High-risk model score: <b>{prob:.1f}%</b></div></div>')


# ---------- 2. Get newer days from Yahoo Finance ----------
def get_new_data(after_date):
    """Download Nifty 50 days after the last date in the CSV.
    Returns an empty table if there is no internet."""
    try:
        import yfinance as yf
        start = after_date + pd.Timedelta(days=1)
        new = yf.Ticker("^NSEI").history(start=start.strftime("%Y-%m-%d"))
        if new.empty:
            return pd.DataFrame()
        new = new.reset_index()
        new["Date"] = pd.to_datetime(new["Date"]).dt.tz_localize(None).dt.normalize()
        return new[["Date", "Open", "High", "Low", "Close"]]
    except Exception:
        return pd.DataFrame()


# ---------- 3. Load data and make the same features as the notebook ----------
@st.cache_data(ttl=3600)   # refresh once every hour
def load_data():
    df = pd.read_csv("NIFTY 50.csv")
    df.columns = df.columns.str.strip()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    csv_end = df["Date"].max()

    # Add newer days (P/E, P/B, Div Yield are not on Yahoo,
    # so the last known values are carried forward)
    new = get_new_data(csv_end)
    df = pd.concat([df, new], ignore_index=True)

    df = df.sort_values("Date").ffill()
    df = df.drop_duplicates(subset="Date").reset_index(drop=True)

    df["Return"] = df["Close"].pct_change() * 100
    df["Return_lag1"] = df["Return"].shift(1)
    df["Return_lag2"] = df["Return"].shift(2)
    df["Vol_5"] = df["Return"].rolling(5).std()
    df["Vol_20"] = df["Return"].rolling(20).std()
    df["Range"] = (df["High"] - df["Low"]) / df["Close"] * 100
    df["MA_Ratio"] = df["Close"] / df["Close"].rolling(20).mean()

    change = df["Close"].diff()
    gain = change.clip(lower=0).rolling(14).mean()
    loss = (-change.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + gain / loss))

    # Actual risk of the next 5 days (only known for past dates)
    df["Future_Vol"] = df["Return"].rolling(5).std().shift(-5)
    return df, csv_end, len(new)


saved = load_model()
model, scaler = saved["model"], saved["scaler"]
features, threshold = saved["features"], saved["threshold"]

df, csv_end, new_rows = load_data()
df = df.dropna(subset=features).reset_index(drop=True)
dates = df["Date"].dt.date


# ---------- 4. Sidebar: inputs ----------
with st.sidebar:
    st.markdown("### NIFTY / PULSE")
    st.caption("MARKET INTELLIGENCE · RESEARCH")
    st.divider()
    st.subheader("Analysis controls")
    chosen = st.date_input("Trading date", value=dates.iloc[-1],
                           min_value=dates.iloc[0], max_value=dates.iloc[-1])
    cut = st.slider("Risk threshold (%)", 30, 70, 50, 5,
                    help="Scores at or above this threshold are classified high risk.")
    st.caption("Lower threshold → higher Recall, more false alarms.")
    st.divider()
    if new_rows > 0:
        st.caption(f"✅ Data till **{dates.iloc[-1]}** (+{new_rows} days from Yahoo Finance)")
    else:
        st.caption(f"ℹ️ Data till **{dates.iloc[-1]}**. No newer rows retrieved; data may be stale.")

st.markdown("""
<div class="hero">
    <div class="eyebrow">NIFTY 50 / MARKET INTELLIGENCE</div>
    <h1>Nifty<span>Pulse</span><sup>50</sup></h1>
    <p>Five-trading-day risk outlook · Random Forest / DNN / LSTM</p>
</div>
""", unsafe_allow_html=True)

# ---------- 5. Predictions from all models ----------
pos = int(df.index[dates <= chosen][-1])        # nearest trading day
row = df.loc[pos]
X = scaler.transform(row[features].to_frame().T.astype(float))
probs = {"Random Forest": model.predict_proba(X)[0][1] * 100}

dnn, lstm = load_dnn(), load_lstm()
if dnn is not None:
    probs["Deep Neural Network"] = float(dnn.predict(X, verbose=0)[0][0]) * 100
if lstm is not None and pos >= WINDOW - 1:
    seq = scaler.transform(df.loc[pos - WINDOW + 1:pos, features].astype(float))
    probs["LSTM"] = float(lstm.predict(seq[None, ...], verbose=0)[0][0]) * 100

avg = sum(probs.values()) / len(probs)
votes_high = sum(p >= cut for p in probs.values())
label, css = ("HIGH RISK", "high") if avg >= cut else ("LOW RISK", "low")
meaning = "The model ensemble is at or above the selected risk threshold." if avg >= cut else "The model ensemble is below the selected risk threshold."

history = df.loc[:pos].copy()
st.caption(f"Selected session: {row.Date.date()} | Latest available: {dates.iloc[-1]} | Daily data, not streaming | {len(probs)} of 3 models available")
page = st.sidebar.radio("Workspace", ["Market overview", "AI risk outlook", "Technical analysis", "Risk analytics", "Fundamentals", "Risk drivers", "Model laboratory", "Data explorer", "Methodology"])
if page == "Market overview":
    st.metric("NIFTY 50 · closing level", f"{row.Close:,.2f}", f"{row.Return:+.2f}%")
    ui.overview(history, row, csv_end, style_chart)
    trend = go.Figure(go.Scatter(x=history.tail(126).Date,y=history.tail(126).Close,fill="tozeroy",line=dict(color="#38BDF8")))
    trend.update_layout(title="Closing levels · recent sessions",height=350,yaxis_rangemode="normal")
    st.plotly_chart(style_chart(trend),use_container_width=True)
if page == "Risk analytics": ui.risk(history, style_chart)
if page == "Fundamentals": ui.fundamentals(row,csv_end)
if page == "Data explorer": ui.explorer(history)

# ----- Tab 1: prediction -----
if page == "AI risk outlook":
    st.caption("01 / MARKET OVERVIEW")
    st.markdown(f"""
    <div class="result {css}">
        <h2>{label}</h2>
        <p>{meaning} &nbsp;|&nbsp; Average high-risk score: <b>{avg:.1f}%</b>
        &nbsp;|&nbsp; {votes_high} of {len(probs)} models say High Risk &nbsp;|&nbsp; Based on {row['Date'].date()}</p>
    </div>""", unsafe_allow_html=True)

    gauge = go.Figure(go.Indicator(mode="gauge+number", value=avg,
        number={"suffix": "%", "font": {"size": 42}},
        title={"text": "Average high-risk model score"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#FB7185" if avg >= cut else "#34D399"},
               "steps": [{"range": [0, cut], "color": "#153B38"}, {"range": [cut, 100], "color": "#482B40"}],
               "threshold": {"line": {"color": "#F8FAFC", "width": 4}, "value": cut}}))
    gauge.update_layout(height=260, margin=dict(l=35,r=35,t=45,b=15))
    st.plotly_chart(style_chart(gauge), use_container_width=True)
    st.caption(f"Classification threshold: {cut}% · Model scores are not calibrated probabilities.")
    st.subheader("Model consensus")
    cols = st.columns(len(probs))
    for c, (name, p) in zip(cols, probs.items()):
        c.markdown(card(name, p, cut), unsafe_allow_html=True)
        c.progress(min(int(p), 100))
    if 0 < votes_high < len(probs):
        st.warning("The models disagree. Treat this period with extra caution.")
    if dnn is None or lstm is None:
        st.caption("DNN/LSTM not loaded. Install TensorFlow and keep the .keras files next to app.py.")

    st.subheader("Market indicators")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nifty Close", f"{row['Close']:,.0f}", f"{row['Return']:+.2f}%")
    c2.metric("5-day volatility", f"{row['Vol_5']:.2f}%")
    c3.metric("20-day volatility", f"{row['Vol_20']:.2f}%")
    c4.metric("RSI", f"{row['RSI']:.0f}")

    if pd.notna(row["Future_Vol"]):
        actual_high = row["Future_Vol"] > threshold
        ok = "✅ Correct" if actual_high == (avg >= cut) else "❌ Wrong"
        st.info(f"What actually happened in the next 5 days: **{'High Risk' if actual_high else 'Low Risk'}** ({ok})")

# ----- Tab 2: charts -----
if page == "Technical analysis":
    ui.technical(history, style_chart)
    with st.expander("Illustrative five-session price range"):
        st.caption("Volatility-based illustration, not a model price forecast or confidence interval. Weekday dates may include exchange holidays.")
        st.caption("02 / PRICE ACTION")
        st.subheader("Market trends")
        recent = df[df["Date"] <= row["Date"]].tail(120)
        line = go.Figure(go.Scatter(x=recent["Date"], y=recent["Close"], mode="lines",
                                    line=dict(color="#38BDF8", width=2)))
        line.update_layout(title="Nifty 50 closing price (last 120 days)", height=300,
                           margin=dict(l=10, r=10, t=40, b=10), yaxis_title="Close")
        st.plotly_chart(style_chart(line), use_container_width=True)

        last60 = recent.tail(60)
        future = pd.bdate_range(row["Date"] + pd.Timedelta(days=1), periods=5)
        move = row["Vol_20"] * (5 ** 0.5) / 100          # typical 5-day move
        upper, lower = row["Close"] * (1 + move), row["Close"] * (1 - move)
        zone = "#FB7185" if avg >= cut else "#34D399"

        candle = go.Figure(go.Candlestick(
            x=last60["Date"], open=last60["Open"], high=last60["High"], low=last60["Low"],
            close=last60["Close"], name="Nifty 50",
            increasing_line_color="#34D399", decreasing_line_color="#FB7185"))
        candle.add_vrect(x0=future[0] - pd.Timedelta(hours=12), x1=future[-1] + pd.Timedelta(hours=12),
                         fillcolor=zone, opacity=0.12, line_width=0,
                         annotation_text=f"Next 5 days: {label}", annotation_position="top left")
        candle.add_trace(go.Scatter(x=[row["Date"], future[-1], future[-1], row["Date"]],
                                    y=[row["Close"], upper, lower, row["Close"]], fill="toself",
                                    fillcolor=zone, opacity=0.25, line=dict(color=zone, dash="dot"),
                                    name="Illustrative range", hoverinfo="skip"))
        candle.update_layout(title="Candles and illustrative volatility range", height=430,
                             xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=40, b=10),
                             legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(style_chart(candle), use_container_width=True)
        st.caption(f"Illustrative range for the next 5 days: **{lower:,.0f}** to **{upper:,.0f}**. "
                   "A rough range, not an exact price prediction.")

# ----- Tab 3: why -----
if page == "Risk drivers":
    st.caption("03 / EXPLAINABILITY")
    st.subheader("What drives the model?")
    st.caption("Global Random Forest feature importance, not a causal explanation of this prediction.")
    importance = pd.Series(model.feature_importances_, index=features).sort_values()
    bar = go.Figure(go.Bar(x=importance.values, y=[NAMES.get(f, f) for f in importance.index],
                           orientation="h", marker_color="#38BDF8"))
    bar.update_layout(title="What the Random Forest looks at most", height=380,
                      margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Importance")
    st.plotly_chart(style_chart(bar), use_container_width=True)
    for f in importance.index[::-1]:
        st.markdown(f"- **{NAMES.get(f, f)}** ({value_text(f, row[f])}): {MEANING.get(f, '')}")

# ----- Tab 4: model comparison -----
if page == "Model laboratory":
    st.caption("04 / MODEL LAB")
    st.subheader("Test-set results (2019 to 2024)")
    st.dataframe(RESULTS.style.format(precision=3, na_rep="-")
                 .highlight_max(subset=["Accuracy", "Recall", "F1-Score", "AUC"], color="#14534A"),
                 hide_index=True)
    comp = go.Figure([go.Bar(name=m, x=RESULTS["Model"][1:], y=RESULTS[m][1:])
                      for m in ["Accuracy", "Recall", "F1-Score"]])
    comp.update_layout(barmode="group", height=380, yaxis_range=[0, 1],
                       title="Accuracy, Recall and F1 by model", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(style_chart(comp), use_container_width=True)
    st.markdown("**Reported results:** L2 DNN has the highest accuracy; Basic DNN has the highest recall, F1 and AUC; Random Forest has the highest precision among the trained models. These are historical test results, not guarantees of future performance.")

# ----- Tab 5: about -----
if page == "Methodology":
    st.caption("05 / PROJECT NOTES")
    st.info("Risk means future realized volatility above the saved training threshold, not direction of price or probability of losing money. Model scores are not calibrated. Historical evaluations are reported from the original project and have not been rerun.")
    st.subheader("Behind NiftyPulse")
    a, b = st.columns(2)
    a.markdown("""
**Problem**
Predict if the next 5 trading days will be High or Low Risk.

**Data**
Bundled Nifty 50 daily data, 2000 to January 2024; newer daily prices from Yahoo Finance.

**Target**
High Risk = next-5-day volatility above the training median (saved training threshold).
""")
    st.caption(f"Saved target threshold: {threshold:.3f}% | {len(features)} model features")
    b.markdown("""
**Models**
- Random Forest: 100 trees, depth 4
- DNN: 64 → 32 → 1 (ReLU, Sigmoid)
- LSTM: last 10 days → LSTM(32) → Dense(16) → 1

**Team**
- Member 1: DNN Architecture
- Member 2: DNN Optimization
- Member 3: DNN Evaluation
""")

st.markdown('<div class="footer">⚠️ Student research project. Not financial advice.</div>',
            unsafe_allow_html=True)
