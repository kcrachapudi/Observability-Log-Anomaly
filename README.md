# 🔍 LogSentinel — Log Anomaly Detector

> **Observability Portfolio Project · Kalyan Rachapudi**
> Unsupervised ML-powered log anomaly detection dashboard built with Streamlit, scikit-learn, and Plotly.

---

## 📋 Table of Contents
- [What This Is](#what-this-is)
- [Live Demo](#live-demo)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Running Locally](#running-locally)
- [Deploying to Streamlit Cloud](#deploying-to-streamlit-cloud)
- [Extending This App](#extending-this-app)
- [Key Concepts](#key-concepts)

---

## What This Is

LogSentinel is a **real-time log anomaly detection dashboard** that simulates what a production observability platform looks like. It demonstrates:

- How **Isolation Forest** (an unsupervised ML algorithm) detects anomalies in log streams without needing labelled training data
- How a **SOC analyst or SRE** would monitor a microservice fleet for abnormal behavior
- How production concepts like response time spikes, CPU saturation, and HTTP error codes correlate with real incidents

All data is **synthetically generated** in Python — no external dependencies or real infrastructure required.

---

## Live Demo

🌐 **[View Live App →](https://your-streamlit-url.streamlit.app)**

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        LogSentinel Architecture                      │
│                                                                      │
│  ┌──────────────────────┐       ┌───────────────────────────────┐   │
│  │   Synthetic Log       │       │      Isolation Forest         │   │
│  │   Generator           │──────▶│      Anomaly Detection        │   │
│  │                       │       │                               │   │
│  │  • 7 microservices    │       │  Features used:               │   │
│  │  • Realistic messages │       │  • response_time_ms           │   │
│  │  • Normal + anomaly   │       │  • request_size_bytes         │   │
│  │    distributions      │       │  • cpu_percentage             │   │
│  │  • Correlated metrics │       │  • log_level (encoded)        │   │
│  │    (latency, CPU,     │       │  • status_code (encoded)      │   │
│  │     request size)     │       │                               │   │
│  └──────────────────────┘       │  Output:                       │   │
│                                  │  • anomaly_pred (bool)        │   │
│  Parameters (Sidebar):           │  • anomaly_score (float)      │   │
│  • Log volume (500–5000)         │  • severity (Critical/        │   │
│  • Anomaly rate (2–25%)          │    Warning/Normal)            │   │
│  • Contamination (2–20%)         └───────────────────────────────┘   │
│  • Random seed                                │                      │
│  • Service filter                             ▼                      │
│  • Severity filter               ┌───────────────────────────────┐   │
│  • Anomalies-only toggle         │      Dashboard Rendering       │   │
│  • Live stream mode              │                               │   │
│                                  │  ┌─────────────────────────┐  │   │
│                                  │  │  KPI Cards (5 metrics)  │  │   │
│                                  │  ├─────────────────────────┤  │   │
│                                  │  │  Anomaly Timeline        │  │   │
│                                  │  │  (dual Y-axis)          │  │   │
│                                  │  ├─────────────────────────┤  │   │
│                                  │  │  Scatter: Score vs RT   │  │   │
│                                  │  │  + Severity Donut       │  │   │
│                                  │  ├─────────────────────────┤  │   │
│                                  │  │  By-Service Bar Chart   │  │   │
│                                  │  ├─────────────────────────┤  │   │
│                                  │  │  Live Log Feed (80 rows)│  │   │
│                                  │  ├─────────────────────────┤  │   │
│                                  │  │  Live Stream Mode        │  │   │
│                                  │  └─────────────────────────┘  │   │
│                                  └───────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘

Data Flow:
  User changes slider → Streamlit re-runs script → generate_logs() called
  (cached if params unchanged) → run_isolation_forest() → filter → render
```

---

## How It Works

### 1. Synthetic Log Generation
The app generates a realistic log stream for 7 microservices. Each log line includes:
- **Timestamp** — spread backwards from now, 1 log per minute + random seconds
- **Service** — one of 7 microservices (api-gateway, auth-service, payment-svc, etc.)
- **Log level** — weighted distribution: ~67% INFO, ~17% WARN, ~17% ERROR
- **Message** — templated with realistic values (query times, user IDs, error codes)
- **Numeric metrics** — response time, CPU%, request size, HTTP status code

Anomalous logs are injected at the configured rate and have distinct statistical signatures:
| Feature | Normal | Anomalous |
|---|---|---|
| Response time | ~150ms (σ=20) | ~2500ms (σ=500) |
| Request size | ~1.2KB (σ=300) | ~8KB (σ=2000) |
| CPU % | ~35% (σ=8) | ~88% (σ=6) |
| Status code | 200 | 500/502/503/429/408 |

### 2. Isolation Forest Detection
The Isolation Forest algorithm detects anomalies **without any labelled training data**:

1. Builds 100 random decision trees
2. For each tree: randomly selects a feature and a split value
3. Repeats until each data point is isolated in its own leaf
4. **Anomalies reach leaf nodes faster** (fewer splits) because they occupy sparse, extreme regions
5. The **anomaly score** = average path length across all trees (shorter = more anomalous)

The `contamination` parameter tells the model what fraction of data to treat as anomalous — the key tuning lever.

### 3. Severity Classification
After scoring, anomalies are classified:
- **Critical** — `anomaly_pred=True` AND `anomaly_score > 0.6`
- **Warning** — `anomaly_pred=True` AND `anomaly_score ≤ 0.6`
- **Normal** — `anomaly_pred=False`

---

## Features

| Feature | Description |
|---|---|
| **KPI Cards** | Total logs, anomalies detected, critical alerts, model precision, error rate |
| **Anomaly Timeline** | 5-min bucketed chart with log volume, anomaly count, and avg latency on dual Y-axis |
| **Scatter Plot** | Anomaly score vs response time, bubble-sized by CPU% — visual model validation |
| **By-Service Chart** | Horizontal bar showing which service has the most anomalies |
| **Severity Donut** | Critical/Warning/Normal proportion breakdown |
| **Live Log Feed** | 80 most recent logs, color-coded by severity with scrollable view |
| **Live Streaming** | Toggle to simulate real-time log tail with 400ms between events |
| **Sidebar Controls** | Full control over data generation and model parameters |
| **Model Precision** | Real-time precision calculation against ground truth labels |

---

## Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `streamlit` | ≥1.32 | Web framework, reactive UI, caching |
| `scikit-learn` | ≥1.3 | Isolation Forest anomaly detection model |
| `pandas` | ≥2.0 | DataFrame operations, aggregation, filtering |
| `numpy` | ≥1.24 | Random distributions for synthetic data |
| `plotly` | ≥5.18 | Interactive charts (scatter, bar, pie, timeline) |

---

## Running Locally

```bash
# 1. Clone or download this folder
cd Observability_Log_Anomaly

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py

# App opens at http://localhost:8501
```

---

## Deploying to Streamlit Community Cloud

```bash
# 1. Create a GitHub repo named Observability_Log_Anomaly
# 2. Push app.py and requirements.txt to the repo root
git init
git add app.py requirements.txt README.md
git commit -m "Initial commit"
git remote add origin https://github.com/kcrachapudi/Observability_Log_Anomaly.git
git push -u origin main

# 3. Go to https://share.streamlit.io
# 4. Click "New app" → select your repo → branch: main → file: app.py
# 5. Click Deploy → live URL in ~60 seconds
```

---

## Extending This App

### Connect to a Real Log Source
```python
# Replace generate_logs() with a real Elasticsearch query:
from elasticsearch import Elasticsearch
es = Elasticsearch("https://your-cluster:9200")
result = es.search(index="logs-*", query={"range": {"@timestamp": {"gte": "now-1h"}}})
df = pd.DataFrame([hit["_source"] for hit in result["hits"]["hits"]])
```

### Add Auto-Refresh
```python
# Add to the top of the script for 30-second auto-refresh:
import time
st.markdown(f'<meta http-equiv="refresh" content="30">', unsafe_allow_html=True)
```

### Export Anomalies to CSV
```python
# Add a download button after the log feed:
anomaly_csv = df_filtered[df_filtered["anomaly_pred"]].to_csv(index=False)
st.download_button("📥 Export Anomalies", anomaly_csv, "anomalies.csv", "text/csv")
```

### Try a Different Algorithm
```python
# Replace IsolationForest with Local Outlier Factor:
from sklearn.neighbors import LocalOutlierFactor
clf = LocalOutlierFactor(contamination=contamination, novelty=False)
preds = clf.fit_predict(features)  # +1 normal, -1 anomaly
```

---

## Key Concepts

### Isolation Forest
An ensemble unsupervised anomaly detection algorithm that works by isolating observations rather than profiling normal data. Unlike density-based methods (DBSCAN) or distance-based methods (LOF), Isolation Forest:
- Scales linearly with dataset size
- Works well in high dimensions
- Requires no distance calculations
- Has a single key parameter: `contamination`

### Streamlit Reactivity
Streamlit re-runs the entire Python script from top to bottom every time a user interacts with a widget. The `@st.cache_data` decorator prevents expensive operations from re-running when their inputs haven't changed — critical for performance with ML models.

### Precision vs Recall
- **Precision** (what this app shows): Of flagged anomalies, what fraction were real? High precision = few false alarms.
- **Recall** (not shown): Of real anomalies, what fraction did we catch? High recall = few missed incidents.
- In production, tune `contamination` to balance these based on your team's tolerance for false positives.

---

*Part of the Observability & SIEM portfolio domain · [View Portfolio](https://kcrachapudi.github.io)*
