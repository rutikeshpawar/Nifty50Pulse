
# 📈 NiftyPulse50 — AI-Powered Market Risk Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-green)


[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://nifty50pulse.streamlit.app)

## 🌐 Live Application

Experience NiftyPulse50 directly in your browser without installing any dependencies.

🚀 **[Launch NiftyPulse50](https://nifty50pulse.streamlit.app)**

> The application is hosted on Streamlit Community Cloud. Initial loading may take some time if the application is inactive.

## 📌 Project Overview

NiftyPulse50 is an AI-powered financial risk prediction system that forecasts the risk of the NIFTY 50 index for the next five trading days using Machine Learning and Deep Learning techniques.

The system combines Random Forest, Deep Neural Networks (DNN), and Long Short-Term Memory (LSTM) models with an interactive Streamlit dashboard to make financial risk analysis more accessible.

## 🎯 Project Objectives

- Predict high-risk and low-risk market conditions.
- Analyze historical market volatility and financial indicators.
- Compare Machine Learning and Deep Learning models.
- Combine multiple model predictions.
- Provide interpretable risk predictions through an interactive dashboard.
- Fetch newer market data using Yahoo Finance.

## ✨ Key Features

- Five-trading-day market risk forecasting.
- Random Forest, DNN and LSTM predictions.
- Ensemble prediction using average model probabilities.
- Adjustable risk classification threshold.
- Historical trading date selection.
- Interactive financial charts.
- Feature importance and risk explanations.
- Model performance comparison.
- Automatic market data updates when internet access is available.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Visualization | Matplotlib, Seaborn, Plotly |
| Web Application | Streamlit |
| Financial Data | Yahoo Finance, Historical CSV |
| Model Persistence | Joblib, Keras |
| Development | Jupyter Notebook |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Historical NIFTY 50 Data] --> C[Data Preprocessing]
    B[Yahoo Finance] --> C
    C --> D[Feature Engineering]
    D --> E[Feature Scaling]
    E --> F[Random Forest]
    E --> G[Deep Neural Network]
    E --> H[LSTM]
    F --> I[Ensemble Prediction]
    G --> I
    H --> I
    I --> J[Risk Classification]
    J --> K[Streamlit Dashboard]
```

## 📊 Feature Engineering

| Feature | Description |
|---|---|
| Vol_5 | Five-day historical volatility |
| Vol_20 | Twenty-day historical volatility |
| Range | Intraday price range |
| MA_Ratio | Price-to-moving-average ratio |
| RSI | Relative Strength Index |
| Return | Daily percentage return |
| Return_lag1 | Previous trading day's return |
| Return_lag2 | Return from two trading days ago |
| P/E | Price-to-earnings ratio |
| P/B | Price-to-book ratio |
| Div Yield | Dividend yield |

The LSTM model uses a sequence of 10 trading days to capture temporal market patterns.

## 🤖 Model Performance

Reported test-set results:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 66.8% | 0.000 | 0.000 | 0.000 | — |
| Tuned Random Forest | 73.8% | 0.641 | 0.484 | 0.551 | 0.769 |
| Basic DNN | 73.5% | 0.593 | 0.643 | 0.617 | 0.788 |
| Optimized DNN | 72.8% | 0.587 | 0.613 | 0.600 | 0.768 |
| L2 DNN | 74.7% | 0.622 | 0.608 | 0.615 | 0.766 |
| LSTM | 74.2% | 0.629 | 0.544 | 0.583 | 0.786 |

### Key Findings

- L2 DNN achieved the highest accuracy of 74.7%.
- Basic DNN achieved the highest F1-score, recall and ROC-AUC.
- Tuned Random Forest achieved the highest precision.
- LSTM captured sequential patterns in historical financial data.

## 📁 Project Structure

```text
NiftyPulse50/
├── .streamlit/
│   └── config.toml
├── app.py
├── NIFTY 50.csv
├── niftypulse_model.pkl
├── niftypulse_dnn.keras
├── niftypulse_lstm.keras
├── NiftyPulse_Mini_Project.ipynb
├── NiftyPulse_Mini_Project_DNN.ipynb
├── NiftyPulse_Report.docx
├── NiftyPulse_Report.pdf
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/NiftyPulse50.git
cd NiftyPulse50
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the application

```bash
streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

## 📱 Dashboard Modules

1. Prediction — Market risk classification and model probabilities.
2. Price Charts — Historical market trends.
3. Why — Risk prediction explanations.
4. Model Comparison — Evaluation metrics across models.
5. About — Project and model information.

## ⚠️ Current Limitations

- Predictions depend on historical market patterns.
- Unexpected economic and geopolitical events may affect reliability.
- Recent P/E, P/B and dividend yield values are carried forward when unavailable.
- Model probabilities are not guaranteed to represent calibrated risk probabilities.
- Market data updates depend on Yahoo Finance availability.
- Model performance may degrade as market conditions change.

## 🔮 Future Enhancements

- XGBoost and LightGBM model comparison.
- Transformer-based time-series forecasting.
- Financial news sentiment analysis using NLP.
- SHAP-based model explainability.
- Walk-forward validation and backtesting.
- Probability calibration.
- MLflow experiment tracking.
- Automated model retraining.
- Docker containerization.
- CI/CD using GitHub Actions.
- Cloud deployment and model monitoring.

## 📚 Learning Outcomes

- Financial time-series analysis.
- Data preprocessing and feature engineering.
- Binary classification.
- Machine Learning model optimization.
- Deep Neural Networks and regularization.
- LSTM-based sequential modeling.
- Model evaluation and comparison.
- Interactive AI application development.

## ⚖️ Disclaimer

This project is developed for educational and research purposes only. It does not constitute financial or investment advice.

## 👨‍💻 Author

**Rutikesh Pawar**

Machine Learning | Deep Learning | Artificial Intelligence

---

⭐ If you find this project useful, consider starring the repository.
