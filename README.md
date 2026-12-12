# NiftyPulse50 | Financial Risk Intelligence

[![Streamlit demo](https://img.shields.io/badge/Streamlit-Live%20demo-FF4B4B)](https://nifty50pulse.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![ML](https://img.shields.io/badge/ML-Random%20Forest%20%7C%20DNN%20%7C%20LSTM-17365D)

An educational NIFTY 50 market-risk classification project that combines machine learning, deep learning and an interactive financial analytics dashboard. It estimates whether volatility over the next five trading sessions will exceed a training-derived threshold; it does not predict price direction or recommend trades.

**Demo:** https://nifty50pulse.streamlit.app — verify that the latest dashboard release is deployed.

## Website access and user guide

**Public website:** [Open NiftyPulse50](https://nifty50pulse.streamlit.app). The latest redesign has not been independently verified on this address.

1. Select a trading date and classification threshold in the sidebar.
2. Open Market Overview and AI Risk Outlook to inspect prices and model scores.
3. Explore technical indicators, risk statistics and historical valuations; check data freshness.
4. Review Risk Drivers, Model Laboratory and Methodology; export records from Data Explorer.

## Dashboard

| Workspace | Features |
|---|---|
| Market overview | OHLC, previous close, multi-period returns, trailing 252-session range |
| AI risk outlook | Ensemble score, risk gauge, individual model scores, consensus, realized historical risk |
| Technical analysis | Candlesticks, SMA 20/50/200, RSI, rolling volatility |
| Risk analytics | Annualized volatility, drawdown, empirical fifth percentile, return distribution |
| Fundamentals | Historical P/E, P/B, dividend yield and stale-data warnings |
| Risk drivers | Global Random Forest feature importance |
| Model laboratory | Historical test-set model comparison |
| Data explorer | Historical observations and CSV download |
| Methodology | Model and data assumptions, limitations |

The interface uses a dark financial theme, custom CSS, sidebar navigation and interactive Plotly charts.

## Data and methodology

- Source: [Kaggle Nifty Indices Dataset](https://www.kaggle.com/datasets/sudalairajkumar/nifty-indices-dataset), 3 January 2000 to 2 January 2024; 5,970 original observations as reported in the project report.
- Optional newer daily OHLC: Yahoo Finance (`^NSEI`). Valuations are carried forward, not refreshed by Yahoo Finance.
- Ten model inputs: Return, Return_lag1, Return_lag2, Vol_5, Vol_20, Range, MA_Ratio, RSI, P/E and P/B.
- Target: standard deviation of the next five daily percentage returns above the training median (approximately 0.947%).
- Chronological split: 4,756 training and 1,189 test rows after preprocessing; scaler fitted on training data.
- Random Forest: tuned using TimeSeriesSplit; 100 trees, maximum depth 4, minimum leaf size 5.
- DNN: 64 and 32 hidden units, sigmoid output. LSTM: 10-session input, 32 LSTM units, 16-unit dense layer, sigmoid output.
- Dashboard: arithmetic mean of available model scores; default classification threshold 50%, adjustable from 30% to 70%. Scores are not calibrated probabilities.

## Historical test results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | .668 | .000 | .000 | .000 | — |
| Tuned Random Forest | .738 | .641 | .484 | .551 | .769 |
| Basic DNN | .735 | .593 | .643 | .617 | .788 |
| Optimized DNN | .728 | .587 | .613 | .600 | .768 |
| L2 DNN | .747 | .622 | .608 | .615 | .766 |
| LSTM | .742 | .629 | .544 | .583 | .786 |

Results are from the original experiments, not a new evaluation of the dashboard ensemble. The L2 DNN has the highest accuracy among the models in this table; the basic DNN has the highest recall, F1 and AUC. The original report also includes classical benchmark experiments.

## Architecture

```mermaid
flowchart TD
    A[Historical CSV] --> C[Daily data and feature engineering]
    B[Yahoo Finance OHLC] --> C
    C --> D[Saved scaler]
    D --> E[Random Forest]
    D --> F[DNN]
    D --> G[LSTM: 10 sessions]
    E --> H[Mean score and threshold]
    F --> H
    G --> H
    H --> I[Streamlit dashboard]
    C --> J[Display-only financial analytics]
    J --> I
```

## Run locally

Use Python 3.12 in an Anaconda environment. From the project root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. Keep the existing dependency pins, especially scikit-learn 1.7.2, to maintain compatibility with the serialized model. Only load trusted model files.

## Project structure

```text
NiftyPulse50/
├── app.py
├── market_ui.py
├── assets/style.css
├── .streamlit/config.toml
├── NIFTY 50.csv
├── niftypulse_model.pkl
├── niftypulse_dnn.keras
├── niftypulse_lstm.keras
├── NiftyPulse_Mini_Project.ipynb
├── NiftyPulse_Mini_Project_DNN.ipynb
├── NiftyPulse_Report.docx
├── NiftyPulse_Report.pdf
├── requirements.txt
└── README.md
```

## Deployment

Streamlit Community Cloud: select the repository, branch and `app.py`, choose Python 3.12, and retain the pinned requirements. Verify all nine workspaces and model availability after deployment.

## Limitations and future work

Daily prices are not streaming quotes; network failures may leave the dashboard on historical data. Valuations may be stale or missing. Historical volatility and drawdown do not guarantee future outcomes. The empirical return percentile is not a guaranteed loss bound. Global feature importance does not explain an individual prediction. Model scores are uncalibrated, and the ensemble has no separately reported test metrics. Future work includes walk-forward evaluation, calibration, local explainability and automated testing. LLM/RAG and news sentiment are reserved for a separate advanced project.

## Documentation and team

- [Editable project report](NiftyPulse_Report.docx)
- [PDF project report](NiftyPulse_Report.pdf)
- [PowerPoint presentation](NiftyPulse_Presentation.pptx)
- Bhakti Rulhe, Vikram Shastri and Rutikesh Pawar — PG-DAI (AI), CDAC Kharghar.

## References and data use

[Kaggle dataset](https://www.kaggle.com/datasets/sudalairajkumar/nifty-indices-dataset) · [Yahoo Finance](https://finance.yahoo.com/quote/%5ENSEI/history/) · [Nifty Indices](https://www.niftyindices.com/reports/historical-data) · [scikit-learn](https://scikit-learn.org/) · [TensorFlow](https://www.tensorflow.org/) · [Streamlit](https://docs.streamlit.io/) · [Plotly](https://plotly.com/python/)

Educational research only; not investment advice. Verify source licensing and redistribution permissions before distributing market data or model artifacts.
