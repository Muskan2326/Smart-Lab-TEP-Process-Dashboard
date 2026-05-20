# 🔬 Smart Lab Analytics: Process Shift Decomposition & Monitoring Dashboard

This repository contains an end-to-end data engineering and unsupervised machine learning pipeline designed to monitor continuous chemical manufacturing processes. Utilizing the industry-benchmark **Tennessee Eastman Process (TEP) Dataset**, the core engine applies multivariate feature standardization and **Principal Component Analysis (PCA)** to isolate anomalies, structural deviations, and operational faults, serving them through an interactive, production-ready **Streamlit web application**.

---

## 📊 Core Features & Engineering Architecture

* **Automated Data Pipeline:** Dynamically fetches and parses high-dimensional continuous sensory data via `kagglehub`.
* **Multivariate Feature Standardization:** Implements `StandardScaler` to handle extreme unit mismatches across structural plant sensors (e.g., matching reactor temperatures in °C, pressures in bars, and flow rates in m³/h to a mean of 0 and variance of 1).
* **Dimensionality Reduction (PCA)**: Condenses dozens of highly correlated chemical metrics into two principal components, capturing the core variance of the system without manual feature flagging.
* **Production-Ready Visualizations:** Renders dual analytical interfaces:
  1. A **Lab Parameter Interdependency Matrix** (Correlation Heatmap) tracking sensor cross-correlations.
  2. An **Unsupervised Process Monitoring Space** mapping real-time operational states and plant anomalies.

---

## 🛠️ Tech Stack & Dependencies

* **Language:** Python 3.x
* **Deployment/UI:** Streamlit
* **Machine Learning:** Scikit-Learn (PCA, StandardScaler)
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn
* **Data Sourcing:** KaggleHub (Tennessee Eastman Process Challenge Dataset)

---

## 🚀 Quick Start & Deployment

### 1. Clone the Project & Navigate
```bash
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name
