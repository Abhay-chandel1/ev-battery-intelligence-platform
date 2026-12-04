# ⚡ EV Battery Intelligence Platform

An intelligent battery analytics platform designed to monitor electric vehicle battery performance, estimate battery health, predict remaining useful life, and detect abnormal thermal behaviour using Machine Learning, Deep Learning and Physics-Based Modelling.

The platform combines battery simulation, predictive analytics and interactive visualisation to demonstrate how AI can support Electric Vehicle (EV) battery management systems.

---

## 🚀 Project Overview

Battery performance and health are critical factors in electric vehicles. Over time, lithium-ion batteries experience capacity degradation, temperature variations and performance changes.

This project aims to develop an intelligent battery monitoring and predictive analytics platform that can:

- Estimate the battery's State of Charge (SOC).
- Predict State of Health (SOH).
- Estimate Remaining Useful Life (RUL).
- Detect abnormal thermal behaviour and potential faults.
- Simulate battery operating conditions.
- Visualise battery performance through an interactive dashboard.
- Expose analytics through a FastAPI backend.

## ✨ Key Features

### 1. State of Charge (SOC) Estimation
- Uses a neural-network-based approach to estimate battery SOC.
- Analyses battery operating parameters over sequential time windows.
- Helps monitor the remaining charge available in the battery.

### 2. State of Health (SOH) Prediction
- Uses XGBoost regression to estimate battery health.
- Analyses capacity degradation across battery cycles.
- Helps identify long-term battery performance deterioration.

### 3. Remaining Useful Life (RUL) Prediction
- Estimates the remaining useful life of the battery.
- Uses historical SOH trends and machine learning.
- Supports predictive battery maintenance.

### 4. Thermal Fault Detection
- Implements Isolation Forest for anomaly detection.
- Identifies unusual battery operating conditions.
- Helps flag potentially abnormal thermal behaviour.

### 5. Physics-Based Battery Simulator
- Generates battery time-series operating data.
- Simulates battery behaviour under different operating conditions.
- Provides data for model development and testing.

### 6. Interactive Dashboard
- Built using Streamlit and Plotly.
- Displays battery performance and predictive analytics.
- Provides visual insights into SOC, SOH, RUL and thermal anomalies.

### 7. REST API
- Uses FastAPI to expose backend functionality.
- Provides an interface for integrating battery analytics with other applications.

---

## 🧠 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | Neural Networks |
| Anomaly Detection | Isolation Forest |
| Visualisation | Plotly |
| Dashboard | Streamlit |
| Backend API | FastAPI, Uvicorn |
| Development Environment | VS Code, Python |

---

## 🏗️ Project Architecture

```text
EV-Battery-Intelligence-Platform/
│
├── api/
│   └── FastAPI backend
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── Trained ML models
│
├── reports/
│   └── Model evaluation reports
│
├── src/
│   ├── config.py
│   ├── utils.py
│   └── Core simulation and ML modules
│
├── requirements.txt
├── run_all.py
└── README.md
```

---

## ⚙️ Machine Learning Methodology

| Task | Algorithm | Objective |
|---|---|---|
| SOC Estimation | Neural Network | Estimate battery charge |
| SOH Prediction | XGBoost | Estimate battery health |
| RUL Prediction | XGBoost | Predict remaining useful life |
| Thermal Fault Detection | Isolation Forest | Detect abnormal operating patterns |

### Battery Data Configuration

The current project configuration includes:

- Number of simulated batteries: 10
- Training batteries: 7
- Validation batteries: 1
- Testing batteries: 2
- Sampling interval: 30 seconds
- Nominal battery capacity: 2 Ah
- End-of-life SOH threshold: 70%
- SOC cutoff: 10%

The dataset is split by battery rather than randomly by individual rows to reduce data leakage between training, validation and testing.

---

## 📦 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Abhay-chandel1/ev-battery-intelligence-platform.git
```

### 2. Navigate to the project directory

```bash
cd ev-battery-intelligence-platform
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install numpy pandas scikit-learn xgboost fastapi uvicorn streamlit plotly
```

Add any additional dependencies used by the implementation to `requirements.txt` so the environment can be reproduced.

---

## ▶️ Running the Project

### Run the complete pipeline

```bash
python run_all.py
```

### Launch the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard provides an interactive interface for exploring battery analytics.

---

## 📊 Expected Outputs

The platform is designed to provide:

- Battery State of Charge estimates.
- Battery State of Health predictions.
- Remaining Useful Life estimates.
- Thermal anomaly detection results.
- Battery performance visualisations.
- Model evaluation metrics.

---

## 🔬 Applications

Potential applications of this platform include:

- Electric vehicle battery monitoring.
- Battery degradation analysis.
- Predictive maintenance.
- Battery thermal anomaly monitoring.
- EV battery performance optimisation.
- Battery management system research.

