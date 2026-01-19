#!/usr/bin/env python3
"""
Live Training Dashboard for Pneumonia Detection
Consistent grid layout with comprehensive training information.

Run with: streamlit run dashboard.py
"""

import streamlit as st
import json
import time
from pathlib import Path
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
import torch
from src.models.explainability import CamExplainer
from src.models.deep_learning import PneumoniaResNet
from src.utils.config import get_device

# Page config - MUST be first Streamlit command
st.set_page_config(
    page_title="Pneumonia AI Training",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DASHBOARD_STATE_FILE = PROJECT_ROOT / "logs" / "training_state.json"

# Consistent design system CSS
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    :root {
        --bg: #f8fafc;
        --bg-secondary: #ffffff;
        --card: #ffffff;
        --card-hover: #f1f5f9;
        --text: #0f172a;
        --text-muted: #64748b;
        --accent: #3b82f6;
        --accent-green: #10b981;
        --accent-amber: #f59e0b;
        --accent-red: #ef4444;
        --border: #e2e8f0;
        --shadow: 0 1px 3px rgba(0, 0, 0, 0.1), 0 1px 2px rgba(0, 0, 0, 0.06);
        
        /* Consistent spacing */
        --gap-xs: 4px;
        --gap-sm: 8px;
        --gap-md: 16px;
        --gap-lg: 24px;
        --gap-xl: 32px;
        
        /* Consistent radius */
        --radius-sm: 8px;
        --radius-md: 12px;
        --radius-lg: 16px;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer, header {visibility: hidden;}

    /* App background */
    .stApp {
        background: linear-gradient(135deg, #f8fafc 0%, #e0e7ff 50%, #f8fafc 100%);
        color: var(--text);
        font-family: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container { 
        padding: var(--gap-lg) var(--gap-xl); 
        max-width: 1600px;
    }

    /* Unified card style */
    .card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: var(--gap-md);
        box-shadow: var(--shadow);
        margin-bottom: var(--gap-md);
    }

    /* Metric cards - consistent sizing */
    div[data-testid="metric-container"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: var(--gap-md);
        box-shadow: var(--shadow);
    }

    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 700;
        color: var(--text);
    }

    div[data-testid="stMetricLabel"] {
        font-size: 12px;
        font-weight: 500;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    div[data-testid="stMetricDelta"] {
        font-size: 12px;
    }

    /* Status badges */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 12px;
        letter-spacing: 0.02em;
        text-transform: uppercase;
    }
    .status-training { background: rgba(16, 185, 129, 0.1); color: #059669; border: 1px solid rgba(16, 185, 129, 0.3); }
    .status-validating { background: rgba(245, 158, 11, 0.1); color: #d97706; border: 1px solid rgba(245, 158, 11, 0.3); }
    .status-completed { background: rgba(59, 130, 246, 0.1); color: #2563eb; border: 1px solid rgba(59, 130, 246, 0.3); }
    .status-failed { background: rgba(239, 68, 68, 0.1); color: #dc2626; border: 1px solid rgba(239, 68, 68, 0.3); }
    .status-waiting { background: rgba(100, 116, 139, 0.1); color: #475569; border: 1px solid rgba(100, 116, 139, 0.3); }

    /* Section headers */
    .section-header {
        font-size: 11px;
        font-weight: 700;
        color: var(--text-muted);
        margin: var(--gap-md) 0 var(--gap-sm) 0;
        text-transform: uppercase;
        letter-spacing: 0.12em;
    }

    /* Info grid cards */
    .info-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: var(--gap-md);
        height: 100%;
    }
    
    .info-card-title {
        font-size: 11px;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: var(--gap-sm);
    }
    
    .info-card-value {
        font-size: 20px;
        font-weight: 700;
        color: var(--text);
    }
    
    .info-card-sub {
        font-size: 12px;
        color: var(--text-muted);
        margin-top: 4px;
    }

    /* Prediction cards */
    .pred-card {
        background: var(--card);
        border-radius: var(--radius-sm);
        padding: var(--gap-sm);
        margin: var(--gap-sm) 0;
        border: 1px solid var(--border);
    }
    .pred-correct { border-left: 3px solid var(--accent-green); }
    .pred-wrong { border-left: 3px solid var(--accent-red); }

    /* Chart containers */
    div[data-testid="stPlotlyChart"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: var(--gap-sm);
        box-shadow: var(--shadow);
    }

    /* Image containers */
    div[data-testid="stImage"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: var(--gap-sm);
        box-shadow: var(--shadow);
    }

    div[data-testid="stImage"] img {
        border-radius: var(--radius-sm);
    }

    /* Hyperparameter grid */
    .hyperparam-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: var(--gap-sm);
    }
    
    .hyperparam-item {
        background: rgba(59, 130, 246, 0.05);
        border-radius: var(--radius-sm);
        padding: var(--gap-sm) var(--gap-md);
    }
    
    .hyperparam-label {
        font-size: 10px;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .hyperparam-value {
        font-size: 14px;
        font-weight: 600;
        color: var(--text);
    }

    /* Progress bars */
    .stProgress > div > div {
        background: var(--accent);
    }
    
    /* Dividers */
    hr {
        border: none;
        border-top: 1px solid var(--border);
        margin: var(--gap-lg) 0;
    }

    /* Footer controls */
    .stSlider {
        padding: 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


def load_state():
    """Load training state from JSON file."""
    default = {
        "status": "waiting",
        "current_epoch": 0,
        "total_epochs": 0,
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_auc": [],
        "learning_rate": [],
        "recent_predictions": [],
        "gpu_memory_used": 0,
        "gpu_memory_total": 0,
        "best_val_acc": 0,
        "best_val_auc": 0,
        "samples_processed": 0,
        "model_architecture": "",
        "device": "",
        "current_image": None,
        "current_prediction": None,
        "current_label": None,
        "current_confidence": 0,
        "current_probs": {},
        "current_batch": 0,
        "total_batches": 0,
        # New fields
        "start_time": None,
        "epoch_times": [],
        "hyperparameters": {},
        "precision": [],
        "recall": [],
        "f1": [],
        "class_accuracies": {},
    }

    try:
        if DASHBOARD_STATE_FILE.exists():
            with open(DASHBOARD_STATE_FILE, "r") as f:
                data = json.load(f)
                default.update(data)
    except:
        pass

    return default


def load_image(image_path):
    """Safely load an image from disk."""
    if not image_path:
        return None
    try:
        path = Path(image_path)
        if not path.exists():
            return None
        image = Image.open(path).convert("RGB")
        image.thumbnail((480, 480))
        return image
    except Exception:
        return None


def format_duration(seconds):
    """Format seconds into readable duration."""
    if seconds is None or seconds < 0:
        return "--"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def calculate_eta(state):
    """Calculate estimated time to completion."""
    epoch_times = state.get("epoch_times", [])
    current_epoch = state.get("current_epoch", 0)
    total_epochs = state.get("total_epochs", 0)

    if not epoch_times or current_epoch >= total_epochs:
        return None

    avg_epoch_time = sum(epoch_times) / len(epoch_times)
    remaining_epochs = total_epochs - current_epoch
    return avg_epoch_time * remaining_epochs


def get_elapsed_time(state):
    """Get elapsed time since training started."""
    start_time = state.get("start_time")
    if not start_time:
        return None
    try:
        start = datetime.fromisoformat(start_time)
        elapsed = (datetime.now() - start).total_seconds()
        return elapsed
    except:
        return None


def create_training_chart(state):
    """Create combined loss/accuracy chart with consistent styling."""
    if not state.get("train_loss"):
        return None

    epochs = list(range(1, len(state["train_loss"]) + 1))

    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("Loss", "Accuracy"), horizontal_spacing=0.1
    )

    # Loss traces
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=state["train_loss"],
            name="Train",
            line=dict(color="#3b82f6", width=2.5),
            mode="lines+markers",
            marker=dict(size=5),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=state["val_loss"],
            name="Val",
            line=dict(color="#10b981", width=2.5),
            mode="lines+markers",
            marker=dict(size=5),
        ),
        row=1,
        col=1,
    )

    # Accuracy traces
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[a * 100 for a in state["train_acc"]],
            name="Train",
            line=dict(color="#3b82f6", width=2.5),
            showlegend=False,
            mode="lines+markers",
            marker=dict(size=5),
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[a * 100 for a in state["val_acc"]],
            name="Val",
            line=dict(color="#10b981", width=2.5),
            showlegend=False,
            mode="lines+markers",
            marker=dict(size=5),
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        height=300,
        margin=dict(l=50, r=30, t=50, b=50),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", size=11, family="Inter"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="center",
            x=0.25,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        hovermode="x unified",
    )

    for i in [1, 2]:
        fig.update_xaxes(
            title_text="Epoch",
            gridcolor="#e2e8f0",
            zeroline=False,
            linecolor="#e2e8f0",
            tickcolor="#94a3b8",
            row=1,
            col=i,
        )
        fig.update_yaxes(
            gridcolor="#e2e8f0",
            zeroline=False,
            linecolor="#e2e8f0",
            tickcolor="#64748b",
            row=1,
            col=i,
        )

    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="%", row=1, col=2, range=[0, 100])

    return fig


def create_lr_chart(state):
    """Create learning rate schedule chart."""
    lr_values = state.get("learning_rate", [])
    if not lr_values:
        return None

    epochs = list(range(1, len(lr_values) + 1))

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=lr_values,
            name="Learning Rate",
            line=dict(color="#f59e0b", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.1)",
            mode="lines+markers",
            marker=dict(size=6),
        )
    )

    fig.update_layout(
        height=180,
        margin=dict(l=50, r=30, t=20, b=40),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", size=11, family="Inter"),
        showlegend=False,
        hovermode="x",
    )

    fig.update_xaxes(
        title_text="Epoch",
        gridcolor="#e2e8f0",
        zeroline=False,
        linecolor="#e2e8f0",
        tickcolor="#94a3b8",
    )
    fig.update_yaxes(
        title_text="LR",
        gridcolor="#e2e8f0",
        zeroline=False,
        linecolor="#e2e8f0",
        tickcolor="#94a3b8",
        tickformat=".1e",
    )

    return fig


def create_auc_chart(state):
    """Create AUC progress chart."""
    if not state.get("val_auc"):
        return None

    epochs = list(range(1, len(state["val_auc"]) + 1))

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=state["val_auc"],
            name="AUC",
            line=dict(color="#8b5cf6", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(139, 92, 246, 0.1)",
            mode="lines+markers",
            marker=dict(size=6),
        )
    )

    best_auc = state.get("best_val_auc", 0)
    if best_auc > 0:
        fig.add_hline(
            y=best_auc,
            line_dash="dot",
            line_color="#f59e0b",
            annotation_text=f"Best: {best_auc:.4f}",
            annotation_position="right",
            annotation_font=dict(color="#f59e0b", size=10),
        )

    fig.update_layout(
        height=180,
        margin=dict(l=50, r=30, t=20, b=40),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", size=11, family="Inter"),
        showlegend=False,
        yaxis=dict(range=[0.4, 1.0]),
        hovermode="x",
    )

    fig.update_xaxes(
        title_text="Epoch",
        gridcolor="#e2e8f0",
        zeroline=False,
        linecolor="#e2e8f0",
        tickcolor="#94a3b8",
    )
    fig.update_yaxes(
        title_text="ROC-AUC",
        gridcolor="#e2e8f0",
        zeroline=False,
        linecolor="#e2e8f0",
        tickcolor="#64748b",
    )

    return fig


def create_gpu_gauge(state):
    """Create GPU memory usage gauge."""
    used = state.get("gpu_memory_used", 0)
    total = state.get("gpu_memory_total", 4) or 4
    pct = (used / total) * 100

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 22, "color": "#f8fafc"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8", "tickwidth": 1},
                "bar": {"color": "#3b82f6", "thickness": 0.75},
                "bgcolor": "#f1f5f9",
                "borderwidth": 0,
                "threshold": {
                    "line": {"color": "#f59e0b", "width": 2},
                    "thickness": 0.75,
                    "value": 90,
                },
                "steps": [
                    {"range": [0, 70], "color": "rgba(59, 130, 246, 0.15)"},
                    {"range": [70, 90], "color": "rgba(245, 158, 11, 0.15)"},
                    {"range": [90, 100], "color": "rgba(239, 68, 68, 0.15)"},
                ],
            },
        )
    )

    fig.update_layout(
        height=140,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor="#ffffff",
        font=dict(color="#0f172a"),
    )

    return fig


def create_probability_chart(state):
    """Create class probability chart."""
    probs = state.get("current_probs") or {}
    if not probs:
        return None

    order = ["NORMAL", "PNEUMONIA"]
    values = [probs.get(label, 0) * 100 for label in order]
    colors = ["#10b981", "#3b82f6"]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=order,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="auto",
            textfont=dict(color="#f8fafc", size=12),
            cliponaxis=False,
        )
    )

    fig.update_layout(
        height=120,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", size=11),
        xaxis=dict(range=[0, 100], showgrid=True, gridcolor="#e2e8f0", zeroline=False),
        yaxis=dict(showgrid=False),
        showlegend=False,
    )

    return fig


def get_status_html(status):
    """Get status badge HTML."""
    icons = {
        "waiting": "⏳",
        "initializing": "⚙️",
        "loading_data": "📂",
        "preparing_data": "🔄",
        "initializing_model": "🧠",
        "training": "🚀",
        "validating": "🔍",
        "completed": "✅",
        "early_stopped": "⏹️",
        "failed": "❌",
    }
    labels = {
        "waiting": ("Waiting", "waiting"),
        "initializing": ("Initializing", "waiting"),
        "loading_data": ("Loading Data", "waiting"),
        "preparing_data": ("Preparing", "waiting"),
        "initializing_model": ("Init Model", "waiting"),
        "training": ("Training", "training"),
        "validating": ("Validating", "validating"),
        "completed": ("Completed", "completed"),
        "early_stopped": ("Early Stopped", "completed"),
        "failed": ("Failed", "failed"),
    }
    text, css_class = labels.get(status, ("Unknown", "waiting"))
    icon = icons.get(status, "❓")
    return f'<span class="status-badge status-{css_class}">{icon} {text}</span>'


def render_hyperparams_native(state):
    """Render hyperparameters using native Streamlit components."""
    hp = state.get("hyperparameters", {})

    # Row 1: Batch Size, Learning Rate
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Batch Size", hp.get("batch_size", "--"))
    with c2:
        st.metric("Learning Rate", hp.get("learning_rate", "--"))

    # Row 2: Optimizer, Weight Decay
    c3, c4 = st.columns(2)
    with c3:
        st.metric("Optimizer", hp.get("optimizer", "--"))
    with c4:
        st.metric("Weight Decay", hp.get("weight_decay", "--"))

    # Row 3: Epochs, Patience
    c5, c6 = st.columns(2)
    with c5:
        st.metric(
            "Epochs",
            f"{state.get('current_epoch', 0)}/{state.get('total_epochs', '--')}",
        )
    with c6:
        st.metric("Patience", hp.get("patience", "--"))


def render_explainability_tab(state):
    """Render the explainability tab for manual inference."""
    st.markdown("### 🧠 Model Explainability (Grad-CAM)")
    st.markdown("Upload a Chest X-Ray to see what the model looks at.")

    col1, col2 = st.columns([1, 2])

    with col1:
        uploaded_file = st.file_uploader("Choose an X-Ray", type=["jpg", "jpeg", "png"])
        
        # Model selection/loading
        best_model_path = DASHBOARD_STATE_FILE.parent.parent / "models" / "best_model.pth"
        
        if not best_model_path.exists():
            st.warning("⚠️ No trained model found yet.")
            return

        if uploaded_file is not None:
             image = Image.open(uploaded_file).convert("RGB")
             st.image(image, caption="Uploaded Image", use_column_width=True)
             
             if st.button("Analyze & Explain", type="primary"):
                 with st.spinner("Analyzing..."):
                     try:
                         # Load model
                         device = get_device()
                         model = PneumoniaResNet(backbone="resnet18", num_classes=2)
                         model.load_state_dict(torch.load(best_model_path, map_location=device))
                         model.to(device)
                         model.eval()

                         # Preprocess
                         # Preprocess
                         # preprocessor() takes path. We should adapt or just do manual preprocessing here to be safe and fast
                         # Let's do manual for now to avoid IO overhead
                         import torchvision.transforms as T
                         preprocess = T.Compose([
                             T.Resize((224, 224)),
                             T.ToTensor(),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                         ])
                         input_tensor = preprocess(image).unsqueeze(0).to(device)

                         # Predict
                         with torch.no_grad():
                             outputs = model(input_tensor)
                             probs = torch.softmax(outputs, dim=1)
                             pred_idx = torch.argmax(probs, dim=1).item()
                             confidence = probs[0][pred_idx].item()
                         
                         labels = ["NORMAL", "PNEUMONIA"]
                         pred_label = labels[pred_idx]

                         # Explain
                         explainer = CamExplainer(model)
                         # CamExplainer expects tensor on device
                         heatmap = explainer.explain(input_tensor, target_class=pred_idx)
                         
                         # Display results
                         st.success(f"Prediction: **{pred_label}** ({confidence:.1%})")
                         
                         with col2:
                             st.image(heatmap, caption=f"Grad-CAM Heatmap ({pred_label})", use_column_width=True)
                             st.info("The heatmap highlights the regions the model focused on to make its decision.")
                             
                     except Exception as e:
                         st.error(f"Error during analysis: {e}")


def main():
    """Main dashboard."""

    # Load state
    state = load_state()
    status = state.get("status", "waiting")

    # ============== HEADER ==============
    header_left, header_right = st.columns([8, 4])

    with header_left:
        st.markdown("# 🫁 Pneumonia AI Training")
        st.markdown("Real-time model training visualization and monitoring")

    with header_right:
        st.markdown(get_status_html(status), unsafe_allow_html=True)
        if state.get("device"):
            device_info = state["device"].upper()
            model_arch = state.get("model_architecture", "")
            st.caption(
                f"**{device_info}** • {model_arch}"
                if model_arch
                else f"**{device_info}**"
            )

    st.markdown("---")
    
    # Tabs
    tab_train, tab_explain = st.tabs(["📊 Training Metrics", "🧠 Explainability"])

    with tab_explain:
        render_explainability_tab(state)

    with tab_train:
        # ============== METRICS ROW (4-column grid) ==============
        m1, m2, m3, m4 = st.columns(4)
    
        epoch = state.get("current_epoch", 0)
        total = state.get("total_epochs", 0)
    
        with m1:
            st.metric("Epoch Progress", f"{epoch}/{total}")
    
        with m2:
            losses = state.get("train_loss", [])
            loss = losses[-1] if losses else 0
            delta = (losses[-1] - losses[-2]) if len(losses) > 1 else None
            st.metric(
                "Train Loss",
                f"{loss:.4f}",
                f"{delta:+.4f}" if delta else None,
                delta_color="inverse",
            )
    
        with m3:
            accs = state.get("val_acc", [])
            acc = accs[-1] * 100 if accs else 0
            best_acc = state.get("best_val_acc", 0) * 100
            st.metric("Val Accuracy", f"{acc:.1f}%", f"Best: {best_acc:.1f}%")
    
        with m4:
            best_auc = state.get("best_val_auc", 0)
            st.metric("Best AUC", f"{best_auc:.4f}")
    
        # ============== TIMING & SAMPLES ROW (4-column grid) ==============
        t1, t2, t3, t4 = st.columns(4)
    
        elapsed = get_elapsed_time(state)
        eta = calculate_eta(state)
        epoch_times = state.get("epoch_times", [])
        avg_epoch = sum(epoch_times) / len(epoch_times) if epoch_times else None
    
        with t1:
            st.metric("Elapsed Time", format_duration(elapsed))
    
        with t2:
            st.metric("ETA", format_duration(eta))
    
        with t3:
            st.metric("Avg Epoch Time", format_duration(avg_epoch))
    
        with t4:
            samples = state.get("samples_processed", 0)
            st.metric("Samples Processed", f"{samples:,}")
    
        # ============== MAIN CONTENT (8:4 grid) ==============
        st.markdown(
            '<p class="section-header">Training Progress</p>', unsafe_allow_html=True
        )
    
        col_main, col_side = st.columns([8, 4])
    
        with col_main:
            # Loss/Accuracy chart
            chart = create_training_chart(state)
            if chart:
                st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
            else:
                st.info(
                    "📊 Training charts will appear here after the first epoch completes."
                )
    
            # Secondary charts row (3-column grid)
            c1, c2, c3 = st.columns(3)
    
            with c1:
                st.markdown('<p class="section-header">ROC-AUC</p>', unsafe_allow_html=True)
                auc_chart = create_auc_chart(state)
                if auc_chart:
                    st.plotly_chart(
                        auc_chart, width="stretch", config={"displayModeBar": False}
                    )
                else:
                    st.caption("Waiting for validation data...")
    
            with c2:
                st.markdown(
                    '<p class="section-header">Learning Rate</p>', unsafe_allow_html=True
                )
                lr_chart = create_lr_chart(state)
                if lr_chart:
                    st.plotly_chart(
                        lr_chart, width="stretch", config={"displayModeBar": False}
                    )
                else:
                    st.caption("Waiting for training data...")
    
            with c3:
                st.markdown(
                    '<p class="section-header">GPU Memory</p>', unsafe_allow_html=True
                )
                gpu_chart = create_gpu_gauge(state)
                st.plotly_chart(
                    gpu_chart, width="stretch", config={"displayModeBar": False}
                )
                used = state.get("gpu_memory_used", 0)
                total_mem = state.get("gpu_memory_total", 0)
                if total_mem:
                    st.caption(f"{used:.1f} GB / {total_mem:.1f} GB")
    
        with col_side:
            # Hyperparameters
            st.markdown(
                '<p class="section-header">Hyperparameters</p>', unsafe_allow_html=True
            )
            render_hyperparams_native(state)
    
            st.markdown("---")
    
            # Live inference
            st.markdown(
                '<p class="section-header">Live Inference</p>', unsafe_allow_html=True
            )
            current_image = load_image(state.get("current_image"))
            if current_image:
                st.image(current_image, width="stretch")
            else:
                st.info("🖼️ Waiting for samples...")
    
            # Prediction
            pred = state.get("current_prediction")
            label = state.get("current_label")
            conf = state.get("current_confidence", 0) or 0
    
            if pred:
                is_correct = pred == label
                icon = "✓" if is_correct else "✗"
                color = "#10b981" if is_correct else "#ef4444"
                st.markdown(
                    f'<span style="color:{color};font-size:18px;font-weight:700;">{icon} {pred}</span>',
                    unsafe_allow_html=True,
                )
                st.caption(f"True: **{label}** • Confidence: **{conf * 100:.1f}%**")
            else:
                st.caption("Waiting for predictions...")
    
            prob_chart = create_probability_chart(state)
            if prob_chart:
                st.plotly_chart(
                    prob_chart, width="stretch", config={"displayModeBar": False}
                )
    
            # Progress bars
            st.markdown('<p class="section-header">Progress</p>', unsafe_allow_html=True)
            if total > 0:
                st.progress(min(1.0, epoch / total))
                st.caption(f"Epoch {epoch}/{total}")
    
            current_batch = state.get("current_batch", 0)
            total_batches = state.get("total_batches", 0)
            if total_batches > 0:
                st.progress(min(1.0, current_batch / total_batches))
                st.caption(f"Batch {current_batch}/{total_batches}")
    
        # ============== RECENT PREDICTIONS (4-column grid) ==============
        preds = state.get("recent_predictions", [])
        if preds:
            st.markdown(
                '<p class="section-header">Recent Predictions</p>', unsafe_allow_html=True
            )
    
            cols = st.columns(4)
            for i, pred in enumerate(preds[-8:]):
                with cols[i % 4]:
                    image = load_image(pred.get("image_path"))
                    if image:
                        st.image(image, width="stretch")
    
                    correct = pred.get("correct", False)
                    css = "pred-correct" if correct else "pred-wrong"
                    icon = "✓" if correct else "✗"
                    confidence = pred.get("confidence", 0) * 100
    
                    st.markdown(
                        f"""
                    <div class="pred-card {css}">
                        <strong>{icon} {pred.get("prediction", "N/A")}</strong><br>
                        <small style="color:#94a3b8">True: {pred.get("label", "N/A")}</small><br>
                        <small style="color:#94a3b8">Conf: {confidence:.1f}%</small>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )
    
        # ============== FOOTER ==============
        st.markdown("---")
        f1, f2, f3 = st.columns([3, 6, 3])
    
        with f1:
            refresh = st.slider("⏱️ Refresh (s)", 1, 10, 2, label_visibility="collapsed")
    
        with f2:
            st.caption("💡 Start training: `python train_with_dashboard.py`")
    
        with f3:
            if st.button("🔄 Refresh Now", width="stretch"):
                st.rerun()
    
        # Auto-refresh
        active_states = [
            "training",
            "validating",
            "initializing",
            "loading_data",
            "preparing_data",
            "initializing_model",
        ]
        if status in active_states:
            time.sleep(refresh)
            st.rerun()
    
    
if __name__ == "__main__":
    main()
