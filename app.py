# NiftyPulse - Risk dashboard (Random Forest + DNN + LSTM)
# Run it with:   streamlit run app.py

import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="NiftyPulse", page_icon="📈", layout="wide")

# ---------- Easy names and one-line meanings for each feature ----------
NAMES = {
    "Vol_20": "20-day jumpiness", "Vol_5": "5-day jumpiness",
    "Range": "Today's swing", "MA_Ratio": "Price vs average",
    "RSI": "RSI (speed meter)", "Return": "Today's move",
    "Return_lag1": "Yesterday's move", "Return_lag2": "Move 2 days ago",
    "P/E": "P/E (how costly)", "P/B": "P/B (price vs assets)",
    "Div Yield": "Dividend yield",
}
MEANING = {
    "Vol_20": "How much the price jumped up and down over the last 20 days. Jumpy past = jumpy future.",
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

# ---------- Page style (colours, cards, fonts) ----------
st.markdown("""
<style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    .hero {
        background: linear-gradient(135deg, #1e3a8a, #2563eb);
        padding: 28px 30px; border-radius: 14px; color: white; margin-bottom: 22px;
    }
    .hero h1 {margin: 0; font-size: 2.2rem; color: white;}
    .hero p  {margin: 6px 0 0; font-size: 1rem; opacity: 0.9;}
    .result {
        padding: 22px 26px; border-radius: 12px; margin: 10px 0 18px;
        border-left: 8px solid; background: #f8fafc;
    }
    .result h2 {margin: 0; font-size: 1.7rem;}
    .result p  {margin: 6px 0 0; color: #475569;}
    .high {border-color: #dc2626;} .high h2 {color: #dc2626;}
    .low  {border-color: #16a34a;} .low h2  {color: #16a34a;}
    .card {padding: 16px 18px; border-radius: 12px; background: #f8fafc;
           border: 1px solid #e2e8f0; border-top: 5px solid; text-align: center;}
    .card h4 {margin: 0; color: #334155; font-size: 1rem;}
    .card .v {font-size: 1.6rem; font-weight: 700; margin: 6px 0 2px;}
    .card .s {color: #64748b; font-size: 0.85rem;}
    .footer {text-align: center; color: #94a3b8; font-size: 0.85rem; margin-top: 30px;}
</style>
""", unsafe_allow_html=True)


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
    color = "#dc2626" if high else "#16a34a"
    return (f'<div class="card" style="border-top-color:{color}"><h4>{title}</h4>'
            f'<div class="v" style="color:{color}">{"HIGH RISK" if high else "LOW RISK"}</div>'
            f'<div class="s">Chance of High Risk: <b>{prob:.1f}%</b></div></div>')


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
    st.header("⚙️ Controls")
    chosen = st.date_input("Trading date", value=dates.iloc[-1],
                           min_value=dates.iloc[0], max_value=dates.iloc[-1])
    cut = st.slider("Risk threshold (%)", 30, 70, 50, 5,
                    help="Above this chance = High Risk. Lower it to catch more risky weeks.")
    st.caption("Lower threshold → higher Recall, more false alarms.")
    st.divider()
    if new_rows > 0:
        st.caption(f"✅ Data till **{dates.iloc[-1]}** (+{new_rows} days from Yahoo Finance)")
    else:
        st.caption(f"ℹ️ Data till **{dates.iloc[-1]}**. Go online to load newer days.")

st.markdown("""
<div class="hero">
    <h1>📈 NiftyPulse</h1>
    <p>Nifty 50 risk forecast for the next 5 trading days · Random Forest · DNN · LSTM</p>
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
meaning = "Expect bigger price swings. Be careful." if avg >= cut else "Market is expected to stay fairly calm."

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔮 Prediction", "📊 Price charts", "🔍 Why",
                                        "🏆 Model comparison", "🧠 About"])

# ----- Tab 1: prediction -----
with tab1:
    st.markdown(f"""
    <div class="result {css}">
        <h2>{label}</h2>
        <p>{meaning} &nbsp;|&nbsp; Average chance of High Risk: <b>{avg:.1f}%</b>
        &nbsp;|&nbsp; {votes_high} of {len(probs)} models say High Risk &nbsp;|&nbsp; Based on {row['Date'].date()}</p>
    </div>""", unsafe_allow_html=True)

    cols = st.columns(len(probs))
    for c, (name, p) in zip(cols, probs.items()):
        c.markdown(card(name, p, cut), unsafe_allow_html=True)
        c.progress(min(int(p), 100))
    if 0 < votes_high < len(probs):
        st.warning("The models disagree. Treat this period with extra caution.")
    if dnn is None or lstm is None:
        st.caption("DNN/LSTM not loaded. Install TensorFlow and keep the .keras files next to app.py.")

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
with tab2:
    recent = df[df["Date"] <= row["Date"]].tail(120)
    line = go.Figure(go.Scatter(x=recent["Date"], y=recent["Close"], mode="lines",
                                line=dict(color="#2563eb", width=2)))
    line.update_layout(title="Nifty 50 closing price (last 120 days)", height=300,
                       margin=dict(l=10, r=10, t=40, b=10), yaxis_title="Close")
    st.plotly_chart(line)

    last60 = recent.tail(60)
    future = pd.bdate_range(row["Date"] + pd.Timedelta(days=1), periods=5)
    move = row["Vol_20"] * (5 ** 0.5) / 100          # typical 5-day move
    upper, lower = row["Close"] * (1 + move), row["Close"] * (1 - move)
    zone = "#dc2626" if avg >= cut else "#16a34a"

    candle = go.Figure(go.Candlestick(
        x=last60["Date"], open=last60["Open"], high=last60["High"], low=last60["Low"],
        close=last60["Close"], name="Nifty 50",
        increasing_line_color="#16a34a", decreasing_line_color="#dc2626"))
    candle.add_vrect(x0=future[0] - pd.Timedelta(hours=12), x1=future[-1] + pd.Timedelta(hours=12),
                     fillcolor=zone, opacity=0.12, line_width=0,
                     annotation_text=f"Next 5 days: {label}", annotation_position="top left")
    candle.add_trace(go.Scatter(x=[row["Date"], future[-1], future[-1], row["Date"]],
                                y=[row["Close"], upper, lower, row["Close"]], fill="toself",
                                fillcolor=zone, opacity=0.25, line=dict(color=zone, dash="dot"),
                                name="Expected range", hoverinfo="skip"))
    candle.update_layout(title="Candle chart with 5-day risk forecast", height=430,
                         xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=40, b=10),
                         legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(candle)
    st.caption(f"Expected range for the next 5 days: **{lower:,.0f}** to **{upper:,.0f}**. "
               "A rough range, not an exact price prediction.")

# ----- Tab 3: why -----
with tab3:
    importance = pd.Series(model.feature_importances_, index=features).sort_values()
    bar = go.Figure(go.Bar(x=importance.values, y=[NAMES.get(f, f) for f in importance.index],
                           orientation="h", marker_color="#2563eb"))
    bar.update_layout(title="What the Random Forest looks at most", height=380,
                      margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Importance")
    st.plotly_chart(bar)
    for f in importance.index[::-1]:
        st.markdown(f"- **{NAMES.get(f, f)}** ({value_text(f, row[f])}): {MEANING.get(f, '')}")

# ----- Tab 4: model comparison -----
with tab4:
    st.subheader("Test-set results (2019 to 2024)")
    st.dataframe(RESULTS.style.format(precision=3, na_rep="-")
                 .highlight_max(subset=["Accuracy", "Recall", "F1-Score", "AUC"], color="#bbf7d0"),
                 hide_index=True)
    comp = go.Figure([go.Bar(name=m, x=RESULTS["Model"][1:], y=RESULTS[m][1:])
                      for m in ["Accuracy", "Recall", "F1-Score"]])
    comp.update_layout(barmode="group", height=380, yaxis_range=[0, 1],
                       title="Accuracy, Recall and F1 by model", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(comp)
    st.markdown("**Takeaway:** accuracy is close for all models. DNN gives the best Recall and AUC, "
                "so it catches more risky weeks. Random Forest gives fewer false alarms.")

# ----- Tab 5: about -----
with tab5:
    a, b = st.columns(2)
    a.markdown("""
**Problem**
Predict if the next 5 trading days will be High or Low Risk.

**Data**
Nifty 50 daily data, 2000 to 2024 (Kaggle), 10 features.

**Target**
High Risk = next-5-day volatility above the training median (0.947%).
""")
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
