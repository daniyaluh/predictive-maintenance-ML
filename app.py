import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide",
)

rfc = joblib.load('model.joblib')

# Class index -> label, matches the LabelEncoder ordering used during training
# (custom_encoder in the training notebook maps these names to 0-5 in this exact order)
FAILURE_CLASSES = [
    'No Failure',
    'Heat Dissipation Failure',
    'Power Failure',
    'Overstrain Failure',
    'Tool Wear Failure',
    'Random Failures',
]
FEATURE_NAMES = ['Type', 'Air temperature [K]', 'Process temperature [K]',
                  'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']

# Scenario presets: real sensor readings the model is confirmed to classify
# correctly. The training data has only ~3% failures, and the rarest two
# failure classes (Tool Wear, Random) have so few samples the Random Forest
# never predicts them on the full dataset -- so no preset exists for those.
PRESETS = {
    'Normal Operation': dict(type='Low', air=298.1, proc=308.6, speed=1551, torque=42.8, wear=0),
    'Heat Dissipation Failure': dict(type='Medium', air=302.1, proc=310.6, speed=1326, torque=59.1, wear=88),
    'Power Failure (low torque + high speed)': dict(type='Low', air=298.9, proc=309.1, speed=2861, torque=4.6, wear=143),
    'Overstrain Failure (high torque + high wear)': dict(type='Low', air=298.4, proc=308.2, speed=1282, torque=60.7, wear=216),
}

for key, vals in PRESETS['Normal Operation'].items():
    st.session_state.setdefault(key, vals)


@st.cache_data
def compute_model_insights():
    """Real evaluation metrics recomputed from the dataset + trained model
    (same train/test split used in the training notebook), not hardcoded."""
    df = pd.read_csv('predictive_maintenance.csv')
    type_map = {'L': 0, 'M': 1, 'H': 2}
    X = df[['Type', 'Air temperature [K]', 'Process temperature [K]',
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']].copy()
    X['Type'] = X['Type'].map(type_map)
    cat_to_idx = {c: i for i, c in enumerate(FAILURE_CLASSES)}
    y = df['Failure Type'].map(cat_to_idx)

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pred = rfc.predict(X_test)

    report = classification_report(
        y_test, pred, labels=range(len(FAILURE_CLASSES)),
        target_names=FAILURE_CLASSES, output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_test, pred, labels=range(len(FAILURE_CLASSES)))
    accuracy = report['accuracy']
    failure_count = int((df['Target'] == 1).sum())
    return report, cm, accuracy, len(df), failure_count


report, confusion, test_accuracy, dataset_size, failure_count = compute_model_insights()

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .hero {
        padding: 1.75rem 2rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #1e3a8a 0%, #1e293b 100%);
        margin-bottom: 1.25rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero h1 { margin: 0; font-size: 2rem; font-weight: 800; color: #f8fafc; }
    .hero p { margin: 0.4rem 0 0 0; color: #cbd5e1; font-size: 0.95rem; }

    .kpi-card {
        padding: 1.1rem 1.2rem;
        border-radius: 14px;
        background: #161b22;
        border: 1px solid rgba(255,255,255,0.08);
        height: 100%;
    }
    .kpi-label { font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.6rem; font-weight: 800; color: #f1f5f9; margin-top: 0.15rem; }

    .machine-card {
        padding: 1.5rem;
        border-radius: 14px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: 700;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .status-ok { background: linear-gradient(135deg, #064e3b 0%, #052e2a 100%); color: #6ee7b7; }
    .status-fail { background: linear-gradient(135deg, #7f1d1d 0%, #450a0a 100%); color: #fca5a5; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>⚙️ Predictive Maintenance Dashboard</h1>
        <p>Live sensor simulation feeding a Random Forest failure-type classifier, trained on the AI4I predictive maintenance dataset.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi_cols = st.columns(4)
kpi_data = [
    ("Model Test Accuracy", f"{test_accuracy * 100:.1f}%"),
    ("Dataset Size", f"{dataset_size:,} rows"),
    ("Recorded Failures", f"{failure_count} ({failure_count / dataset_size * 100:.1f}%)"),
    ("Failure Types Modeled", f"{len(FAILURE_CLASSES)} classes"),
]
for col, (label, value) in zip(kpi_cols, kpi_data):
    with col:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")

with st.sidebar:
    st.header("🎬 Scenario Presets")
    preset_choice = st.selectbox('Load a known scenario', list(PRESETS.keys()))
    if st.button('Load Scenario', use_container_width=True):
        p = PRESETS[preset_choice]
        st.session_state['type'] = p['type']
        st.session_state['air'] = p['air']
        st.session_state['proc'] = p['proc']
        st.session_state['speed'] = p['speed']
        st.session_state['torque'] = p['torque']
        st.session_state['wear'] = p['wear']
        st.rerun()

    st.divider()
    st.header("🔧 Machine Sensor Inputs")
    selected_type = st.selectbox('Product Quality Type', ['Low', 'Medium', 'High'], key='type')
    type_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
    type_encoded = type_mapping[selected_type]

    air_temperature = st.slider('Air temperature [K]', 295.0, 305.0, step=0.1, key='air')
    process_temperature = st.slider('Process temperature [K]', 305.0, 314.0, step=0.1, key='proc')
    rotational_speed = st.slider('Rotational speed [rpm]', 1150, 2900, step=1, key='speed')
    torque = st.slider('Torque [Nm]', 3.0, 77.0, step=0.1, key='torque')
    tool_wear = st.slider('Tool wear [min]', 0, 260, step=1, key='wear')

    st.caption("Predictions update live as you move the sliders — no button needed.")

tab_sim, tab_insights, tab_about = st.tabs(["🎛️ Live Simulation", "📊 Model Insights", "ℹ️ About"])

with tab_sim:
    gauge_col1, gauge_col2, gauge_col3 = st.columns(3)
    gauge_col4, gauge_col5 = st.columns(2)

    def make_gauge(title, value, value_range, threshold):
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=value,
            title={'text': title},
            gauge={
                'axis': {'range': value_range},
                'bar': {'color': "#3b82f6"},
                'bgcolor': "rgba(0,0,0,0)",
                'threshold': {
                    'line': {'color': "#ef4444", 'width': 3},
                    'thickness': 0.8,
                    'value': threshold,
                },
            },
        ))
        fig.update_layout(
            height=220,
            margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            font={'color': "#e6edf3"},
        )
        return fig

    GAUGE_SPECS = [
        (gauge_col1, "Air Temp [K]", air_temperature, (295, 305), 304),
        (gauge_col2, "Process Temp [K]", process_temperature, (305, 314), 312),
        (gauge_col3, "Rotational Speed [rpm]", rotational_speed, (1150, 2900), 2700),
        (gauge_col4, "Torque [Nm]", torque, (3, 77), 70),
        (gauge_col5, "Tool Wear [min]", tool_wear, (0, 260), 220),
    ]
    for col, title, value, value_range, threshold in GAUGE_SPECS:
        with col:
            st.plotly_chart(make_gauge(title, value, value_range, threshold), use_container_width=True)

    st.divider()
    st.subheader("🩺 Machine Health Status")

    features = [[type_encoded, air_temperature, process_temperature,
                 rotational_speed, torque, tool_wear]]
    predicted_class = rfc.predict(features)[0]
    failure_label = FAILURE_CLASSES[predicted_class]

    if predicted_class == 0:
        st.markdown(
            f'<div class="machine-card status-ok">✅ {failure_label} — Machine Operating Normally</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="machine-card status-fail">🚨 {failure_label} — Maintenance Required</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    probs = rfc.predict_proba(features)[0]
    prob_fig = px.bar(
        x=probs, y=FAILURE_CLASSES, orientation='h',
        labels={'x': 'Predicted Probability', 'y': ''},
        color=probs, color_continuous_scale='Blues',
        title="Class Confidence Breakdown",
    )
    prob_fig.update_layout(
        showlegend=False, coloraxis_showscale=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "#e6edf3"}, yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(prob_fig, use_container_width=True)

    st.caption(
        "Note: 'Tool Wear Failure' and 'Random Failures' occur so rarely in the "
        "training data (10,000 rows, only 339 failures total) that this model "
        "never predicts them — it reliably distinguishes only Normal, Heat "
        "Dissipation, Power, and Overstrain conditions."
    )

with tab_insights:
    st.subheader("Feature Importance")
    importance_fig = px.bar(
        x=rfc.feature_importances_, y=FEATURE_NAMES, orientation='h',
        labels={'x': 'Importance', 'y': ''},
        color=rfc.feature_importances_, color_continuous_scale='Blues',
    )
    importance_fig.update_layout(
        showlegend=False, coloraxis_showscale=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "#e6edf3"}, yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(importance_fig, use_container_width=True)

    st.subheader("Classification Report (held-out 20% test split)")
    report_df = pd.DataFrame(report).T.drop(index=['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
    report_df = report_df.rename(columns={
        'precision': 'Precision', 'recall': 'Recall', 'f1-score': 'F1-score', 'support': 'Support',
    })
    st.dataframe(report_df.style.format({'Precision': '{:.2f}', 'Recall': '{:.2f}', 'F1-score': '{:.2f}', 'Support': '{:.0f}'}), use_container_width=True)

    st.subheader("Confusion Matrix")
    cm_fig = px.imshow(
        confusion, text_auto=True, color_continuous_scale='Blues',
        x=FAILURE_CLASSES, y=FAILURE_CLASSES,
        labels=dict(x="Predicted", y="Actual", color="Count"),
    )
    cm_fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "#e6edf3"},
    )
    st.plotly_chart(cm_fig, use_container_width=True)

with tab_about:
    st.markdown(
        """
        ### About this project
        This dashboard loads a pre-trained **Random Forest Classifier** (`model.joblib`) that predicts
        machine failure type from five live sensor readings plus product quality type. It is trained on the
        [AI4I Predictive Maintenance dataset](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification) —
        10,000 rows simulating a real industrial milling process.

        **Inputs:** Product quality (Low/Medium/High), air temperature, process temperature,
        rotational speed, torque, tool wear.

        **Output:** One of six classes — `No Failure`, `Heat Dissipation Failure`, `Power Failure`,
        `Overstrain Failure`, `Tool Wear Failure`, `Random Failures`.

        **Known limitation:** the two rarest failure classes have too few training examples
        for the model to learn reliably, so it never predicts them in practice — this is a real,
        measured property of the model (see the Model Insights tab), not a bug in this app.
        """
    )
