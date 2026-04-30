# =============================================================================
# LogSentinel — Log Anomaly Detector
# =============================================================================
# PROJECT   : Observability_Log_Anomaly
# AUTHOR    : Kalyan Rachapudi
# PURPOSE   : Demonstrates real-world log anomaly detection using the Isolation
#             Forest unsupervised ML algorithm. Simulates a production microservice
#             log stream and flags anomalous events in real time.
#
# WHAT THIS APP DOES
# ------------------
# 1. Generates synthetic server logs mimicking real microservice log streams
#    (timestamps, services, log levels, messages, response times, CPU%, etc.)
# 2. Runs Isolation Forest — an unsupervised ML model — over the logs to detect
#    anomalies WITHOUT needing labelled training data (just like production).
# 3. Displays results as an interactive SOC-style dashboard with:
#      - KPI summary cards (total logs, anomalies, critical alerts, precision, error rate)
#      - Anomaly timeline with log volume overlay and latency on dual Y-axis
#      - Anomaly score vs response time scatter plot (bubble size = CPU%)
#      - Per-service anomaly bar chart
#      - Severity donut chart
#      - Color-coded scrollable live log feed
#      - Optional live streaming mode (simulates real-time log tail)
#
# HOW TO RUN LOCALLY
# ------------------
#   pip install -r requirements.txt
#   streamlit run app.py
#
# HOW TO DEPLOY TO STREAMLIT COMMUNITY CLOUD
# -------------------------------------------
#   1. Push this folder to a GitHub repo (Observability_Log_Anomaly)
#   2. Go to https://share.streamlit.io → New app
#   3. Set: repo=your-repo, branch=main, main file=app.py
#   4. Click Deploy — live URL in ~60 seconds, free forever
#
# EXTENDING THIS APP (ideas for future versions)
# -----------------------------------------------
#   - Connect to real log source: Elasticsearch, AWS CloudWatch, Kafka topic
#   - Add st.experimental_rerun() on a timer for true auto-refresh
#   - Persist anomaly history to SQLite or PostgreSQL
#   - Add email/Slack alerting when Critical anomalies are detected
#   - Export flagged anomalies to CSV with st.download_button()
#   - Try other algorithms: DBSCAN, Autoencoder, LOF (Local Outlier Factor)
#   - Add log parsing for real log formats (Apache, Nginx, syslog)
#
# KEY CONCEPTS DEMONSTRATED
# --------------------------
#   Isolation Forest   : Unsupervised anomaly detection — isolates outliers by
#                        randomly partitioning feature space. Anomalies are
#                        isolated faster (fewer splits) than normal points.
#   contamination      : Tells the model what fraction of the dataset to treat
#                        as anomalies. Tune to your expected anomaly rate.
#   @st.cache_data     : Streamlit caching — prevents re-running expensive
#                        functions on every user interaction. TTL=60 means
#                        cache expires and refreshes after 60 seconds.
#   secondary_y axis   : Plotly technique to overlay two metrics with different
#                        scales on the same chart (e.g., count + latency ms).
#   st.empty()         : Creates a placeholder UI slot that can be updated
#                        in a loop — key to the live streaming effect.
# =============================================================================

# ── Standard library imports ──────────────────────────────────────────────────
import streamlit as st               # Web framework — renders UI, handles reactive state
import pandas as pd                  # DataFrame operations — filtering, grouping, aggregation
import numpy as np                   # Numerical arrays — random distributions, math ops
import plotly.graph_objects as go    # Low-level Plotly — full control over chart elements
import plotly.express as px          # High-level Plotly — quick expressive charts
from plotly.subplots import make_subplots  # Multi-axis chart layouts
from sklearn.ensemble import IsolationForest  # Core ML anomaly detection model
from datetime import datetime, timedelta     # Timestamp generation and arithmetic
import random                        # Python random for synthetic data variety
import time                          # sleep() delays in live streaming mode

# =============================================================================
# PAGE CONFIGURATION
# Must be the FIRST Streamlit call in the script — raises an error if not.
# Sets browser tab title, icon, and default layout.
# layout="wide" uses full browser width (vs "centered" which is narrower).
# initial_sidebar_state="expanded" opens sidebar by default.
# =============================================================================
st.set_page_config(
    page_title="LogSentinel — Log Anomaly Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CUSTOM CSS STYLING
# Streamlit uses st.markdown(unsafe_allow_html=True) to inject CSS.
# This is the standard approach for theming beyond built-in theme options.
#
# NOTE: Streamlit's internal class names (e.g. [class*="css"]) can change
# between versions. If styles break after upgrading Streamlit, open browser
# DevTools → inspect the element → find the new class name.
# =============================================================================
st.markdown("""
<style>
  /* Import DM Sans (UI text) and DM Mono (log lines) from Google Fonts */
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500&family=DM+Mono&display=swap');
  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

  /* Dark navy — matches real SOC/observability tool aesthetic (Datadog, Grafana dark) */
  .stApp { background: #0b1120; }

  /* KPI metric cards — gradient with subtle blue border glow */
  .metric-card {
    background: linear-gradient(135deg, #0f1a2e 0%, #0a1628 100%);
    border: 1px solid rgba(99,179,237,0.2);
    border-radius: 12px; padding: 1.1rem 1.3rem;
  }
  .metric-val   { font-size: 2rem; font-weight: 500; line-height: 1; }
  .metric-lbl   { font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase;
                  color: rgba(255,255,255,0.45); margin-top: 4px; }
  .metric-delta { font-size: 0.78rem; margin-top: 6px; }

  /* Severity badge pills — shown inline in the log feed and cards */
  .anomaly-pill { display:inline-block; padding:2px 10px; border-radius:20px; font-size:0.72rem; font-weight:500; }
  .pill-critical { background:rgba(245,101,101,0.18); color:#fc8181; border:1px solid rgba(245,101,101,0.4); }
  .pill-warning  { background:rgba(237,137,54,0.18);  color:#f6ad55; border:1px solid rgba(237,137,54,0.4); }
  .pill-normal   { background:rgba(72,187,120,0.18);  color:#68d391; border:1px solid rgba(72,187,120,0.4); }

  /* Log line rows — monospace font, left border color indicates severity */
  .log-line {
    font-family:'DM Mono',monospace; font-size:0.75rem;
    padding:4px 10px; border-radius:6px; margin-bottom:3px;
    border-left:3px solid transparent;
  }
  .log-anomaly { background:rgba(245,101,101,0.1); border-left-color:#fc8181; color:#fbd5d5; } /* Red = Critical */
  .log-warning { background:rgba(237,137,54,0.08);  border-left-color:#f6ad55; color:#fde8c8; } /* Amber = Warning */
  .log-normal  { background:rgba(255,255,255,0.03); border-left-color:#4a5568;  color:#a0aec0; } /* Dim = Normal */

  /* Section labels above each chart block */
  .section-head {
    font-size:0.7rem; font-weight:500; letter-spacing:0.12em; text-transform:uppercase;
    color:rgba(255,255,255,0.35); margin-bottom:0.75rem; padding-bottom:0.5rem;
    border-bottom:1px solid rgba(255,255,255,0.07);
  }
  div[data-testid="stSidebar"] { background:#080f1e; border-right:1px solid rgba(99,179,237,0.1); }
  .stSelectbox label, .stSlider label, .stCheckbox label { color:rgba(255,255,255,0.6)!important; font-size:0.8rem!important; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# CONSTANTS — SYNTHETIC DATA VOCABULARY
# Defines the "universe" of possible values for generated log data.
# In a real integration these would come from live service discovery or config.
# =============================================================================

# Microservice names — typical cloud-native stack
SERVICES = [
    "api-gateway",   # Entry point for all external traffic — routes to downstream services
    "auth-service",  # JWT token validation, OAuth, session management
    "payment-svc",   # Payment processing — highest criticality service
    "user-db",       # Database proxy — connection pooling, query routing
    "cache-layer",   # Redis/Memcached — reduces DB load for frequent reads
    "ml-inference",  # ML model serving — typically high latency, CPU intensive
    "notif-svc",     # Email/SMS/push notifications — often async, fire-and-forget
]

# Log level distribution — weighted toward INFO to mimic real log streams
# Real production logs: ~80% INFO, ~10% WARN, ~5% ERROR, ~5% DEBUG
LOG_LEVELS = ["INFO", "INFO", "INFO", "INFO", "WARN", "ERROR"]

# Normal operation messages — routine events, healthy system behavior
NORMAL_MESSAGES = [
    "Request processed successfully",
    "Cache hit ratio: {:.1f}%",
    "DB query completed in {}ms",
    "Health check passed",
    "Token validated for user_{}",
    "Batch job completed: {} records",
    "Connection pool: {}/{} active",
    "Rate limit: {}/1000 req/min",
]

# Anomaly messages — these represent real production incident patterns
ANOMALY_MESSAGES = [
    "CRITICAL: Memory usage at {}% — OOM imminent",              # OOM = Out Of Memory
    "ERROR: DB connection timeout after {}ms — pool exhausted",   # DB saturation
    "ALERT: {} failed login attempts from 192.168.{}.{}",        # Credential attack
    "CRITICAL: Disk I/O latency spike: {}ms (threshold: 200ms)", # Storage bottleneck
    "ERROR: SSL certificate expires in {} hours",                 # Certificate expiry alert
    "ALERT: Unusual traffic pattern — {} req/s (baseline: 45)",  # DDoS or traffic spike
    "CRITICAL: Service {} unreachable — circuit breaker OPEN",   # Cascading failure pattern
    "ERROR: Data corruption detected in partition-{}",            # Data integrity problem
]


# =============================================================================
# FUNCTION: generate_logs()
# Generates a synthetic log DataFrame that mimics real microservice output.
#
# @st.cache_data(ttl=60) — IMPORTANT:
#   Streamlit re-runs the entire script on every widget interaction.
#   Without caching, 1500 logs would be regenerated on every slider move.
#   With caching, the function result is stored in memory and reused until:
#     (a) the input parameters change, or
#     (b) 60 seconds have elapsed (TTL = Time To Live)
#
# Parameters:
#   n_logs       : int   — Number of log lines to generate (500–5000)
#   anomaly_rate : float — Fraction of logs that are anomalous (0.02–0.25)
#   seed         : int   — Random seed for reproducibility
#
# Returns: pd.DataFrame with columns:
#   timestamp        — datetime: when the log was emitted
#   service          — str: which microservice emitted it
#   level            — str: INFO / WARN / ERROR
#   message          — str: human-readable log message
#   response_time_ms — float: request duration (anomalies spike to ~2500ms)
#   status_code      — int: HTTP status (200=normal, 500/502/503/429=anomaly)
#   is_anomaly_true  — bool: GROUND TRUTH label (for precision evaluation)
#   request_size     — float: payload bytes (anomalies are ~6x larger)
#   cpu_pct          — float: CPU% at log time (anomalies spike to ~88%)
# =============================================================================
@st.cache_data(ttl=60)
def generate_logs(n_logs, anomaly_rate, seed):
    random.seed(seed)       # Fix Python RNG — same seed = same choices
    np.random.seed(seed)    # Fix NumPy RNG — same seed = same distributions
    now  = datetime.now()
    logs = []

    for i in range(n_logs):
        # Spread logs backwards from now — oldest log = n_logs minutes ago
        # Random seconds within each minute = realistic timestamp spread
        ts      = now - timedelta(minutes=n_logs-i) + timedelta(seconds=random.randint(0,59))
        service = random.choice(SERVICES)

        # Bernoulli trial: is this log an anomaly?
        is_anomaly = random.random() < anomaly_rate

        if is_anomaly:
            # Fill anomaly message template with alarming values
            msg_tmpl = random.choice(ANOMALY_MESSAGES)
            vals = [
                random.randint(80, 99),     # Memory % — danger zone is >80%
                random.randint(2000, 9000), # Timeout ms — should be <200ms normally
                random.randint(50, 500),    # Failed logins — >10 is suspicious
                random.randint(1, 254),     # Source IP octet
                random.randint(1, 254),     # Source IP octet
                random.randint(1, 48),      # Hours to cert expiry — <72h is urgent
                random.randint(200, 800),   # req/s — baseline is 45 req/s
                service,                    # Used in circuit breaker message
                random.randint(1, 32),      # Partition number for corruption msg
            ]
            try:    msg = msg_tmpl.format(*vals)
            except: msg = msg_tmpl.format(vals[0])  # Fallback for single-placeholder templates
            level = "ERROR" if ("CRITICAL" in msg or "ERROR" in msg) else "WARN"
        else:
            # Fill normal message template with healthy values
            msg_tmpl = random.choice(NORMAL_MESSAGES)
            vals = [
                random.uniform(60, 95),     # Cache hit % — healthy is >60%
                random.randint(5, 150),     # DB query ms — healthy is <200ms
                random.randint(1000, 9999), # User ID
                random.randint(1, 100),     # Records processed
                random.randint(10, 40),     # Active pool connections
                random.randint(50, 200),    # Current rate limit usage
                random.randint(200, 1000),  # Total pool size
            ]
            try:    msg = msg_tmpl.format(*vals)
            except: msg = msg_tmpl.format(vals[0])
            level = random.choice(LOG_LEVELS)  # Weighted toward INFO

        # Generate correlated numeric features:
        # Normal: low latency (~150ms), small payload (~1.2KB), moderate CPU (~35%)
        # Anomaly: high latency (~2500ms), large payload (~8KB), high CPU (~88%)
        # The distributions OVERLAP intentionally — just like real data
        response_time = np.random.normal(150, 20)   if not is_anomaly else np.random.normal(2500, 500)
        error_code    = 200                          if not is_anomaly else random.choice([500,502,503,429,408])
        request_size  = np.random.normal(1200, 300) if not is_anomaly else np.random.normal(8000, 2000)
        cpu_pct       = np.random.normal(35, 8)     if not is_anomaly else np.random.normal(88, 6)

        logs.append({
            "timestamp":        ts,
            "service":          service,
            "level":            level,
            "message":          msg,
            "response_time_ms": max(1, response_time),  # Clamp: no negative latency
            "status_code":      error_code,
            "is_anomaly_true":  is_anomaly,              # Ground truth for model evaluation
            "request_size":     request_size,
            "cpu_pct":          cpu_pct,
        })

    return pd.DataFrame(logs)


# =============================================================================
# FUNCTION: run_isolation_forest()
# Applies Isolation Forest anomaly detection to the log DataFrame.
#
# HOW ISOLATION FOREST WORKS (important to understand for interviews):
#   1. Builds an ensemble of binary decision trees (like Random Forest)
#   2. For each tree: randomly select a feature, randomly select a split value
#   3. Repeat until each data point is isolated in its own leaf node
#   4. Key insight: ANOMALIES are isolated in FEWER splits because they sit in
#      sparse, extreme regions of the feature space
#   5. Normal points require MORE splits because they're densely clustered
#   6. Anomaly score = average path length across all trees (shorter = anomalous)
#   7. 100% unsupervised — no labels needed, just like real production monitoring
#
# When to use Isolation Forest vs other approaches:
#   - Use IF when: no labelled data, high-dimensional features, fast inference needed
#   - Use DBSCAN when: you need cluster assignments, not just anomaly flags
#   - Use Autoencoder when: temporal/sequential patterns matter (time-series logs)
#   - Use LOF when: anomalies are defined by local neighborhood density
#
# Parameters:
#   df            : pd.DataFrame — from generate_logs()
#   contamination : float        — expected fraction of anomalies (0.02–0.20)
#                                  Too low → misses real anomalies (false negatives)
#                                  Too high → flags normal logs (false positives)
#
# Returns: df with 3 new columns:
#   anomaly_pred  — bool:  True if flagged as anomaly
#   anomaly_score — float: higher = more anomalous (inverted IF score)
#   severity      — str:   "Critical" / "Warning" / "Normal"
# =============================================================================
def run_isolation_forest(df, contamination):
    # Feature matrix — WHAT the model learns from
    # Choosing features is the most important decision in anomaly detection
    features = df[["response_time_ms", "request_size", "cpu_pct"]].copy()

    # Encode categorical → numeric (ML models require numeric input)
    # INFO=0, WARN=1, ERROR=2 preserves the natural ordinal relationship
    features["level_enc"]  = df["level"].map({"INFO":0,"WARN":1,"ERROR":2}).fillna(0)
    # Binary encoding: 200 OK = 0 (good), anything else = 1 (problem signal)
    features["status_enc"] = df["status_code"].apply(lambda x: 0 if x==200 else 1)

    clf = IsolationForest(
        contamination=contamination,  # Expected fraction of anomalies
        random_state=42,              # Fixed seed for reproducible results
        n_estimators=100              # 100 trees — more = stable but slower
    )

    # fit_predict(): trains the model AND predicts in one step
    # Output: +1 for normal, -1 for anomaly
    preds  = clf.fit_predict(features)

    # score_samples(): raw anomaly scores (more negative = more anomalous)
    # We negate: higher positive score = more anomalous (easier to reason about)
    scores = clf.score_samples(features)

    df = df.copy()  # Always copy — avoids mutating the @st.cache_data result
    df["anomaly_pred"]  = (preds == -1)    # True = model flagged as anomaly
    df["anomaly_score"] = -scores           # Flip sign for intuitive direction

    # Severity classification based on anomaly score threshold
    # Threshold 0.6 is empirical — tune based on acceptable false positive rate
    # Higher threshold → fewer Critical alerts (more conservative)
    # Lower threshold → more Critical alerts (more aggressive)
    df["severity"] = df.apply(
        lambda r: "Critical" if r["anomaly_pred"] and r["anomaly_score"] > 0.6
                  else ("Warning" if r["anomaly_pred"] else "Normal"),
        axis=1
    )
    return df


# =============================================================================
# SIDEBAR — INTERACTIVE CONTROLS
# st.sidebar is a context manager — all widgets inside appear in the sidebar.
# Every widget interaction triggers a full script re-run (Streamlit's reactive
# execution model). Cached functions skip re-computation if inputs unchanged.
# =============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    # ── Data Generation Controls ───────────────────────────────────────────────
    st.markdown('<div class="section-head">Data Settings</div>', unsafe_allow_html=True)

    n_logs = st.slider(
        "Log volume",
        min_value=500, max_value=5000, value=1500, step=100,
        help=(
            "How many synthetic log lines to generate and analyze.\n\n"
            "• 500–1000: Fast, good for exploration\n"
            "• 1500–2500: Balanced — recommended default\n"
            "• 3000–5000: More statistically stable but slower to render\n\n"
            "Real production systems generate millions of logs/hour."
        )
    )

    anomaly_rate = st.slider(
        "Anomaly rate (%)",
        min_value=2, max_value=25, value=8, step=1,
        help=(
            "Percentage of generated logs that are TRULY anomalous (ground truth).\n\n"
            "This controls the DATA GENERATOR, not the ML model.\n\n"
            "• Real systems: typically 1–5% anomaly rate\n"
            "• Higher values: more anomalies to detect, easier for model\n"
            "• Try matching this to the contamination slider for best precision\n\n"
            "Watch the 'Model Precision' KPI card change as you tune this."
        )
    ) / 100

    contamination = st.slider(
        "IF contamination (%)",
        min_value=2, max_value=20, value=8, step=1,
        help=(
            "What fraction of data the Isolation Forest MODEL assumes is anomalous.\n\n"
            "This is the key tuning parameter for the model:\n\n"
            "• Match to anomaly rate → balanced precision/recall\n"
            "• Set lower than anomaly rate → stricter, fewer but more confident flags\n"
            "• Set higher than anomaly rate → more sensitive, catches more but false positives\n\n"
            "In production, you'd tune this using validation data with known labels."
        )
    ) / 100

    seed = st.number_input(
        "Random seed",
        value=42, step=1,
        help=(
            "Controls random number generation for reproducibility.\n\n"
            "Same seed + same slider values = identical data and model results.\n"
            "Change this to generate a completely different log stream with "
            "the same statistical properties."
        )
    )

    # ── Display Filters ────────────────────────────────────────────────────────
    st.markdown('<div class="section-head" style="margin-top:1.5rem">Filters</div>', unsafe_allow_html=True)

    sel_services = st.multiselect(
        "Services",
        options=SERVICES,
        default=SERVICES,
        help=(
            "Filter which microservices to include in the analysis.\n\n"
            "Remove a service to exclude ALL its logs from charts and feed.\n"
            "Useful for isolating a specific service under investigation."
        )
    )

    sel_severity = st.multiselect(
        "Severity",
        options=["Critical", "Warning", "Normal"],
        default=["Critical", "Warning", "Normal"],
        help=(
            "Filter log feed and all charts by severity.\n\n"
            "• Deselect 'Normal' to focus only on anomalous logs\n"
            "• Select only 'Critical' for P1 incident triage\n"
            "• All three selected = full picture (default)"
        )
    )

    show_only_anomalies = st.checkbox(
        "Show anomalies only",
        value=False,
        help=(
            "When checked: hides all Normal log lines from the log feed.\n"
            "Equivalent to running: grep -E 'ERROR|CRITICAL|ANOMALY' in a real log tail."
        )
    )

    # ── Live Streaming Mode ────────────────────────────────────────────────────
    st.markdown('<div class="section-head" style="margin-top:1.5rem">Live Mode</div>', unsafe_allow_html=True)

    live_mode = st.toggle(
        "Stream live logs",
        value=False,
        help=(
            "Simulates a real-time log stream by generating and displaying "
            "15 new log events one at a time with 400ms between each.\n\n"
            "This mimics what 'kubectl logs -f' or 'tail -f /var/log/app.log' "
            "looks like in a real production environment.\n\n"
            "Toggle OFF to stop the stream."
        )
    )

    st.markdown("---")
    st.caption("Model: Isolation Forest · 5 features · n_estimators=100")
    st.caption("v1.0 · Kalyan Rachapudi · Observability Portfolio")


# =============================================================================
# DATA PIPELINE — runs every time user interacts with a widget
# Order: generate raw logs → run ML model → apply UI filters
# =============================================================================
with st.spinner("Ingesting log stream..."):
    df_raw = generate_logs(n_logs, anomaly_rate, int(seed))
    df     = run_isolation_forest(df_raw, contamination)

# Apply sidebar filters using boolean indexing
df_filtered = df[df["service"].isin(sel_services) & df["severity"].isin(sel_severity)]
if show_only_anomalies:
    df_filtered = df_filtered[df_filtered["anomaly_pred"]]


# =============================================================================
# HEADER
# =============================================================================
st.markdown("""
<div style="display:flex;align-items:center;gap:12px;margin-bottom:0.25rem">
  <div style="font-size:1.8rem">🔍</div>
  <div>
    <div style="font-size:1.4rem;font-weight:500;color:#e2e8f0">LogSentinel — Log Anomaly Detector</div>
    <div style="font-size:0.8rem;color:rgba(255,255,255,0.4)">
      Isolation Forest · Real-time log stream analysis · Synthetic microservice data
    </div>
  </div>
  <div style="margin-left:auto">
    <span style="background:rgba(72,187,120,0.15);color:#68d391;border:1px solid rgba(72,187,120,0.3);
    padding:4px 12px;border-radius:20px;font-size:0.75rem">● LIVE</span>
  </div>
</div>
<hr style="border:none;border-top:1px solid rgba(255,255,255,0.07);margin:1rem 0 1.5rem">
""", unsafe_allow_html=True)


# =============================================================================
# KPI METRIC CARDS
# Five numbers that give an instant health snapshot — the first thing a
# SOC analyst or SRE looks at during an incident.
# =============================================================================
total      = len(df_filtered)
anomalies  = df_filtered["anomaly_pred"].sum()
critical   = (df_filtered["severity"] == "Critical").sum()

# Precision = TP / (TP + FP) — of all model-flagged anomalies, how many were real?
# Uses is_anomaly_true (ground truth) vs anomaly_pred (model output)
# High precision = model rarely cries wolf
precision  = (df_filtered["anomaly_pred"] & df_filtered["is_anomaly_true"]).sum() / max(anomalies, 1)
avg_lat    = df_filtered["response_time_ms"].mean()
error_rate = (df_filtered["status_code"] != 200).mean() * 100

c1, c2, c3, c4, c5 = st.columns(5)
kpis = [
    (c1, str(total),              "Total Log Lines",    "#63b3ed", ""),
    (c2, str(anomalies),          "Anomalies Detected", "#fc8181", f"↑ {anomalies/max(total,1)*100:.1f}% of stream"),
    (c3, str(critical),           "Critical Alerts",    "#f6ad55", "Require immediate action"),
    (c4, f"{precision*100:.0f}%", "Model Precision",    "#68d391", "vs ground truth labels"),
    (c5, f"{error_rate:.1f}%",    "Error Rate",         "#b794f4", f"Avg latency {avg_lat:.0f}ms"),
]
for col, val, lbl, color, delta in kpis:
    with col:
        st.markdown(f"""<div class="metric-card">
          <div class="metric-val" style="color:{color}">{val}</div>
          <div class="metric-lbl">{lbl}</div>
          <div class="metric-delta" style="color:rgba(255,255,255,0.35)">{delta}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# =============================================================================
# ROW 1: ANOMALY TIMELINE (wide) + BY-SERVICE BAR CHART (narrow)
# Timeline: 3 overlaid series on dual Y-axis showing when anomalies spiked
# Service chart: which microservice is generating the most anomalies
# =============================================================================
col_a, col_b = st.columns([3, 1])  # 3:1 width ratio

with col_a:
    st.markdown('<div class="section-head">Anomaly Timeline</div>', unsafe_allow_html=True)

    # Aggregate to 5-minute windows — smooths noise, shows trends
    # dt.floor("5min") rounds each timestamp DOWN to the nearest 5-minute mark
    df_time           = df_filtered.copy()
    df_time["minute"] = df_time["timestamp"].dt.floor("5min")
    agg = df_time.groupby("minute").agg(
        total    =("anomaly_pred", "count"),    # All logs in window
        anomalies=("anomaly_pred", "sum"),      # Anomalous logs in window
        avg_rt   =("response_time_ms", "mean")  # Average latency in window
    ).reset_index()

    # Dual Y-axis: left = counts, right = latency (ms)
    # make_subplots with secondary_y=True enables the right axis
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Blue filled area = total log volume (context/background)
    fig.add_trace(go.Scatter(
        x=agg["minute"], y=agg["total"], name="Log volume",
        fill="tozeroy", fillcolor="rgba(99,179,237,0.08)",
        line=dict(color="rgba(99,179,237,0.4)", width=1), mode="lines"
    ), secondary_y=False)

    # Red line + markers = anomaly count — the primary signal
    fig.add_trace(go.Scatter(
        x=agg["minute"], y=agg["anomalies"], name="Anomalies",
        line=dict(color="#fc8181", width=2), mode="lines+markers",
        marker=dict(size=5, color="#fc8181")
    ), secondary_y=False)

    # Orange dotted line = average latency on RIGHT axis (different unit: ms)
    fig.add_trace(go.Scatter(
        x=agg["minute"], y=agg["avg_rt"], name="Avg latency (ms)",
        line=dict(color="#f6ad55", width=1.5, dash="dot"), mode="lines"
    ), secondary_y=True)

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="rgba(255,255,255,0.5)", size=11),
        legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=0, r=0, t=10, b=0), height=220,
        xaxis =dict(gridcolor="rgba(255,255,255,0.04)"),
        yaxis =dict(gridcolor="rgba(255,255,255,0.04)"),
        yaxis2=dict(gridcolor="rgba(0,0,0,0)", showgrid=False),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_b:
    st.markdown('<div class="section-head">By Service</div>', unsafe_allow_html=True)

    # Horizontal bar — easier to read long service names than vertical
    svc_anom = (df_filtered[df_filtered["anomaly_pred"]]
                .groupby("service").size()
                .reset_index(name="count")
                .sort_values("count", ascending=True))  # ascending=True → largest at top

    fig2 = go.Figure(go.Bar(
        x=svc_anom["count"], y=svc_anom["service"], orientation="h",
        marker=dict(color="#fc8181", opacity=0.75),
        text=svc_anom["count"], textposition="outside",
        textfont=dict(color="rgba(255,255,255,0.6)", size=10)
    ))
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="rgba(255,255,255,0.5)", size=10),
        margin=dict(l=0, r=30, t=0, b=0), height=220,
        xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig2, use_container_width=True)


# =============================================================================
# ROW 2: SCATTER PLOT (anomaly score vs latency) + SEVERITY DONUT
# Scatter: visual proof that the model works — anomalies cluster top-right
# Donut:   proportion breakdown of Critical / Warning / Normal
# =============================================================================
col_c, col_d = st.columns([2, 1])

with col_c:
    st.markdown('<div class="section-head">Anomaly Score vs Response Time</div>', unsafe_allow_html=True)

    # Bubble chart: x=latency, y=anomaly score, size=CPU%, color=severity
    # Expected pattern: anomalies cluster in the TOP-RIGHT quadrant
    # (high latency + high anomaly score) — this validates the model is working
    fig3 = px.scatter(
        df_filtered,
        x="response_time_ms", y="anomaly_score",
        color="severity", size="cpu_pct",  # Bubble size encodes a 4th dimension
        color_discrete_map={"Critical":"#fc8181","Warning":"#f6ad55","Normal":"#4a5568"},
        opacity=0.75, size_max=14,
        labels={"response_time_ms":"Response Time (ms)","anomaly_score":"Anomaly Score","cpu_pct":"CPU%"}
    )
    fig3.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="rgba(255,255,255,0.5)", size=11),
        legend=dict(orientation="h", y=1.08, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=0, r=0, t=10, b=0), height=260,
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    st.plotly_chart(fig3, use_container_width=True)

with col_d:
    st.markdown('<div class="section-head">Severity Breakdown</div>', unsafe_allow_html=True)

    sev_counts = df_filtered["severity"].value_counts()
    # Donut chart: hole=0.65 creates the center cutout
    # Values 0=full pie, 1=empty ring, 0.65=standard donut proportion
    fig4 = go.Figure(go.Pie(
        labels=sev_counts.index, values=sev_counts.values, hole=0.65,
        marker=dict(colors=["#fc8181","#f6ad55","#2d3748"],
                    line=dict(color="#0b1120", width=2)),
        textfont=dict(size=11, color="rgba(255,255,255,0.7)"),
        hovertemplate="%{label}: %{value} (%{percent})<extra></extra>"
    ))
    fig4.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0,r=0,t=0,b=0),
        height=260, showlegend=True,
        legend=dict(orientation="v", font=dict(color="rgba(255,255,255,0.55)",size=11),
                    bgcolor="rgba(0,0,0,0)")
    )
    st.plotly_chart(fig4, use_container_width=True)


# =============================================================================
# LIVE LOG FEED
# Renders the 80 most recent logs as styled HTML rows.
# Color coding mirrors real observability tools: red=error, amber=warn, dim=info.
#
# WHY HTML INSTEAD OF st.dataframe()?
# st.dataframe() can't apply per-row background colors or custom fonts.
# HTML/CSS gives full styling control. Trade-off: no built-in sort/filter.
# For sortable/filterable logs: use st.dataframe() with st.column_config instead.
# =============================================================================
st.markdown('<div class="section-head">Live Log Feed</div>', unsafe_allow_html=True)

display_df = df_filtered.sort_values("timestamp", ascending=False).head(80)

log_html = ""
for _, row in display_df.iterrows():
    ts  = row["timestamp"].strftime("%H:%M:%S")
    svc = row["service"]
    lvl = row["level"]
    msg = row["message"]
    rt  = f"{row['response_time_ms']:.0f}ms"
    sc  = row["status_code"]

    if row["severity"] == "Critical":
        css_class = "log-anomaly"
        badge     = '<span class="anomaly-pill pill-critical">CRITICAL</span>'
    elif row["severity"] == "Warning":
        css_class = "log-warning"
        badge     = '<span class="anomaly-pill pill-warning">ANOMALY</span>'
    else:
        css_class = "log-normal"
        badge     = ""

    log_html += f"""
    <div class="log-line {css_class}">
      <span style="color:rgba(255,255,255,0.3)">{ts}</span>
      <span style="color:#63b3ed;margin:0 8px">[{svc}]</span>
      <span style="color:#f6ad55;margin-right:8px">{lvl}</span>
      {msg}
      <span style="float:right;color:rgba(255,255,255,0.25)">{rt} · {sc} {badge}</span>
    </div>"""

# Wrap in scrollable div — max-height prevents the feed overwhelming the page
st.markdown(f'<div style="max-height:380px;overflow-y:auto;padding:4px">{log_html}</div>',
            unsafe_allow_html=True)


# =============================================================================
# LIVE STREAMING MODE
# Simulates a real-time log tail by generating and rendering events one-by-one.
#
# HOW st.empty() WORKS:
#   st.empty() reserves a UI slot at the current position.
#   placeholder.markdown() REPLACES (not appends) the slot's content.
#   Each loop iteration overwrites the previous line — creating the animation.
#
# REAL-WORLD EQUIVALENT:
#   kubectl logs -f my-pod          ← Kubernetes log tail
#   tail -f /var/log/app.log        ← Linux log tail
#   datadog live tail               ← Datadog equivalent
#
# LIMITATION: The loop blocks Streamlit's main thread.
# Production improvement: use st.experimental_fragment() with auto-rerun,
# or WebSockets for true non-blocking streaming.
# =============================================================================
if live_mode:
    st.markdown('<div class="section-head" style="margin-top:1.5rem">Streaming New Events</div>',
                unsafe_allow_html=True)
    placeholder = st.empty()  # Reserve UI slot for streaming output

    for i in range(15):
        new_seed = int(seed) + i + 1000  # Different seed per event for variety
        row_df   = generate_logs(1, anomaly_rate, new_seed)
        row_df   = run_isolation_forest(row_df, contamination)
        row      = row_df.iloc[0]

        ts  = datetime.now().strftime("%H:%M:%S.%f")[:-3]  # Millisecond precision
        svc = row["service"]
        msg = row["message"]

        if row["anomaly_pred"]:
            css_class = "log-anomaly" if row["severity"]=="Critical" else "log-warning"
            badge_cls = "pill-critical" if row["severity"]=="Critical" else "pill-warning"
            badge_txt = "CRITICAL" if row["severity"]=="Critical" else "ANOMALY"
            badge     = f'<span class="anomaly-pill {badge_cls}">{badge_txt}</span>'
        else:
            css_class = "log-normal"
            badge     = ""

        # REPLACE placeholder content with this event (not append)
        placeholder.markdown(
            f'<div class="log-line {css_class}">'
            f'<span style="color:rgba(255,255,255,0.3)">{ts}</span>'
            f'<span style="color:#63b3ed;margin:0 8px">[{svc}]</span>'
            f'{msg} {badge}</div>',
            unsafe_allow_html=True
        )
        time.sleep(0.4)  # 400ms between events — lower for faster stream


# =============================================================================
# FOOTER
# =============================================================================
st.markdown("""
<hr style="border:none;border-top:1px solid rgba(255,255,255,0.07);margin:2rem 0 1rem">
<div style="text-align:center;color:rgba(255,255,255,0.2);font-size:0.75rem">
  Isolation Forest · scikit-learn · Plotly · Synthetic log data · Kalyan Rachapudi
</div>
""", unsafe_allow_html=True)
