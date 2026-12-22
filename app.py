import streamlit as st
import pandas as pd
import joblib
import re
import plotly.express as px
import plotly.graph_objects as go
import html

from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SMS Intelligence | AI Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# =====================================================
# 2. LOAD MODEL AND DATASET
# =====================================================

@st.cache_resource
def load_models():
    svm = joblib.load(MODEL_DIR / "svm_model.pkl")
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
    return svm, vectorizer

@st.cache_data
def load_dataset():
    file_path = DATA_DIR / "SMSSpamCollection"

    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="latin-1"
    )

    df = df.drop_duplicates().reset_index(drop=True)
    return df

model, tfidf = load_models()
df = load_dataset()

# =====================================================
# 3. MODEL PERFORMANCE RESULTS
# =====================================================

performance = pd.DataFrame({
    "Model": [
        "Support Vector Machine",
        "Logistic Regression",
        "Naive Bayes"
    ],
    "Accuracy": [97.78, 95.94, 94.78],
    "Precision": [95.76, 94.95, 100.00],
    "Recall": [86.26, 71.76, 58.78],
    "F1 Score": [90.76, 81.74, 74.04]
})

# Confusion matrix from the evaluated SVM test set
confusion_values = [[898, 5], [18, 113]]

# =====================================================
# 4. SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

# =====================================================
# 5. TEXT PREPROCESSING
# =====================================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# =====================================================
# 6. MODERN THEME & CUSTOM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main application background - Deep Obsidian Slate */
.stApp {
    background: radial-gradient(circle at top right, #131C31 0%, #0B0F19 55%, #070A12 100%);
    color: #F8FAFC;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1424 0%, #090D16 100%);
    border-right: 1px solid #1E293B;
}

[data-testid="stSidebar"] h1 {
    background: linear-gradient(90deg, #38BDF8, #818CF8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #E2E8F0 !important;
    letter-spacing: 0.5px;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Headings and text */
h1 {
    color: #FFFFFF !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
}

h2, h3 {
    color: #F1F5F9 !important;
    font-weight: 700 !important;
}

p, label, .stCaption {
    color: #94A3B8;
}

/* Glassmorphism Equal-height metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.65), rgba(15, 23, 42, 0.85));
    backdrop-filter: blur(10px);
    border: 1px solid rgba(56, 189, 248, 0.18);
    border-radius: 16px;
    padding: 22px 20px;
    min-height: 135px;
    height: 135px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    transition: all 0.25s ease;
    overflow: hidden;
}

[data-testid="stMetric"]:hover {
    border-color: #38BDF8;
    box-shadow: 0 10px 28px rgba(56, 189, 248, 0.18);
    transform: translateY(-4px);
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-size: 13px !important;
    font-weight: 700;
    letter-spacing: 0.8px;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-size: 32px !important;
    font-weight: 800;
}

[data-testid="stMetricDelta"] {
    font-size: 13px;
    font-weight: 600;
}

/* Primary Buttons */
.stButton > button {
    background: linear-gradient(135deg, #0284C7 0%, #3B82F6 100%);
    color: #FFFFFF;
    border: 1px solid rgba(125, 211, 252, 0.4);
    border-radius: 12px;
    font-weight: 700;
    font-size: 15px;
    padding: 12px 24px;
    letter-spacing: 0.3px;
    box-shadow: 0 4px 15px rgba(2, 132, 199, 0.35);
    transition: all 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #0EA5E9 0%, #60A5FA 100%);
    color: #FFFFFF;
    border-color: #7DD3FC;
    box-shadow: 0 6px 22px rgba(14, 165, 233, 0.5);
    transform: translateY(-1px);
}

/* Text area */
div[data-testid="stTextArea"] textarea {
    background-color: #0F172A;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 14px;
    font-size: 15px;
    padding: 14px;
    transition: all 0.2s ease;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: #38BDF8;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25);
}

/* Select boxes */
div[data-baseweb="select"] > div {
    background-color: #0F172A;
    border-color: #334155;
    color: #F8FAFC;
    border-radius: 10px;
}

/* Dataframes and alerts */
[data-testid="stDataFrame"] {
    border: 1px solid #1E293B;
    border-radius: 14px;
    overflow: hidden;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #1E293B;
}

/* Custom Detection Result Cards (SPAM RED & HAM GREEN) */
.result-card-spam {
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.45) 0%, rgba(220, 38, 38, 0.15) 100%);
    border: 1.5px solid #EF4444;
    border-left: 8px solid #EF4444;
    border-radius: 16px;
    padding: 24px 28px;
    margin: 15px 0;
    box-shadow: 0 10px 30px rgba(239, 68, 68, 0.22);
    animation: fadeIn 0.4s ease-in-out;
}

.result-card-ham {
    background: linear-gradient(135deg, rgba(6, 78, 59, 0.45) 0%, rgba(16, 185, 129, 0.15) 100%);
    border: 1.5px solid #10B981;
    border-left: 8px solid #10B981;
    border-radius: 16px;
    padding: 24px 28px;
    margin: 15px 0;
    box-shadow: 0 10px 30px rgba(16, 185, 129, 0.22);
    animation: fadeIn 0.4s ease-in-out;
}

.result-badge-spam {
    display: inline-block;
    background: rgba(239, 68, 68, 0.2);
    color: #FCA5A5;
    border: 1px solid rgba(239, 68, 68, 0.5);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 10px;
}

.result-badge-ham {
    display: inline-block;
    background: rgba(16, 185, 129, 0.2);
    color: #6EE7B7;
    border: 1px solid rgba(16, 185, 129, 0.5);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 10px;
}

.result-title-spam {
    color: #F87171;
    font-size: 24px;
    font-weight: 800;
    margin: 0 0 8px 0;
}

.result-title-ham {
    color: #34D399;
    font-size: 24px;
    font-weight: 800;
    margin: 0 0 8px 0;
}

.result-desc {
    color: #E2E8F0;
    font-size: 15px;
    margin: 0 0 14px 0;
    line-height: 1.5;
}

.result-msg-preview {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 10px;
    padding: 12px 16px;
    color: #CBD5E1;
    font-size: 14px;
    font-style: italic;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #090D16;
}

::-webkit-scrollbar-thumb {
    background: #334155;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #475569;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 7. PLOTLY CHART THEME
# =====================================================

COLORS = {
    "teal": "#10B981",      # Emerald Green for Ham / Safe
    "coral": "#EF4444",     # Crimson Red for Spam / Threat
    "purple": "#818CF8",    # Indigo Accent
    "blue": "#38BDF8",      # Sky Cyan Accent
    "orange": "#F59E0B",    # Amber Accent
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "background": "#0F172A"
}

def style_chart(fig, height=350):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, Arial",
            color="#CBD5E1"
        ),
        height=height,
        margin=dict(l=20, r=20, t=45, b=25),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    return fig

# =====================================================
# 8. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# 🛡️ SMS")
st.sidebar.markdown("### INTELLIGENCE")
st.sidebar.caption("AI-Powered Threat Detection")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Threat Analysis",
        "Model Performance",
        "Live SMS Detector",
        "About System"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### SYSTEM STATUS")
st.sidebar.success("● ML Model Loaded")
st.sidebar.success("● Dataset Connected")

st.sidebar.caption(
    "Support Vector Machine | TF-IDF"
)

# =====================================================
# 9. OVERVIEW DASHBOARD
# =====================================================

if page == "Overview":

    st.title("🛡️ SMS Intelligence Dashboard")
    st.caption(
        "AI-powered SMS classification, dataset insights and model analytics"
    )

    total = len(df)
    ham_count = int((df["label"] == "ham").sum())
    spam_count = int((df["label"] == "spam").sum())

    ham_percentage = ham_count / total * 100
    spam_percentage = spam_count / total * 100

    # KPI CARDS - FOUR EQUAL COLUMNS
    c1, c2, c3, c4 = st.columns(4, gap="medium")

    with c1:
        st.metric("TOTAL MESSAGES", f"{total:,}")

    with c2:
        st.metric("SAFE MESSAGES (HAM)", f"{ham_count:,}", f"{ham_percentage:.2f}%")

    with c3:
        st.metric("SPAM MESSAGES", f"{spam_count:,}", f"-{spam_percentage:.2f}%", delta_color="inverse")

    with c4:
        st.metric("SVM ACCURACY", "97.78%", "Test set")

    st.write("")
    st.divider()

    # DONUT + BAR CHART
    left, right = st.columns(2)

    with left:

        st.subheader("Message Distribution")
        st.caption("Actual cleaned dataset composition")

        distribution = pd.DataFrame({
            "Category": ["Ham", "Spam"],
            "Messages": [ham_count, spam_count]
        })

        fig = px.pie(
            distribution,
            names="Category",
            values="Messages",
            hole=0.68,
            color="Category",
            color_discrete_map={
                "Ham": COLORS["teal"],
                "Spam": COLORS["coral"]
            }
        )

        fig.update_traces(
            textinfo="percent",
            textfont_size=15,
            marker=dict(line=dict(color="#0B0F19", width=3))
        )

        fig.add_annotation(
            text=f"<b>{total:,}</b><br><sup>Messages</sup>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20, color="white")
        )

        st.plotly_chart(
            style_chart(fig, 370),
            use_container_width=True
        )

    with right:

        st.subheader("Dataset Category Analysis")
        st.caption("Number of legitimate and spam messages")

        fig = px.bar(
            distribution,
            x="Category",
            y="Messages",
            color="Category",
            color_discrete_map={
                "Ham": COLORS["teal"],
                "Spam": COLORS["coral"]
            },
            text="Messages"
        )

        fig.update_traces(
            textposition="outside",
            marker_line_width=0
        )

        fig.update_yaxes(title="Number of Messages")
        fig.update_xaxes(title="Message Category")

        st.plotly_chart(
            style_chart(fig, 370),
            use_container_width=True
        )

    st.divider()

    # MODEL ACCURACY
    st.subheader("Machine Learning Model Comparison")
    st.caption("Accuracy achieved on the same held-out test set")

    fig = px.bar(
        performance,
        x="Accuracy",
        y="Model",
        orientation="h",
        color="Model",
        color_discrete_sequence=[
            COLORS["blue"],
            COLORS["purple"],
            COLORS["orange"]
        ],
        text="Accuracy"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_xaxes(
        title="Accuracy (%)",
        range=[0, 110]
    )

    fig.update_yaxes(title="")

    st.plotly_chart(
        style_chart(fig, 330),
        use_container_width=True
    )

    st.info(
        "Best model: Support Vector Machine (SVM) with 97.78% test accuracy."
    )

# =====================================================
# 10. THREAT ANALYSIS
# =====================================================

elif page == "Threat Analysis":

    st.title("🚨 Threat & Message Analysis")
    st.caption("Explore the distribution and characteristics of SMS messages.")

    total = len(df)
    ham_count = int((df["label"] == "ham").sum())
    spam_count = int((df["label"] == "spam").sum())

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Messages", f"{total:,}")
    col2.metric("Ham Percentage", f"{ham_count / total * 100:.2f}%")
    col3.metric("Spam Percentage", f"{spam_count / total * 100:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Ham vs Spam Composition")

        fig = go.Figure(data=[
            go.Pie(
                labels=["Ham", "Spam"],
                values=[ham_count, spam_count],
                hole=0.65,
                marker=dict(
                    colors=[COLORS["teal"], COLORS["coral"]],
                    line=dict(color="#0B0F19", width=3)
                ),
                textinfo="label+percent"
            )
        ])

        st.plotly_chart(
            style_chart(fig, 370),
            use_container_width=True
        )

    with right:

        st.subheader("Message Length Distribution")

        df_analysis = df.copy()
        df_analysis["Message Length"] = df_analysis["message"].str.len()

        fig = px.histogram(
            df_analysis,
            x="Message Length",
            color="label",
            nbins=35,
            color_discrete_map={
                "ham": COLORS["teal"],
                "spam": COLORS["coral"]
            },
            barmode="overlay",
            opacity=0.75
        )

        fig.update_xaxes(title="Characters per Message")
        fig.update_yaxes(title="Number of Messages")

        st.plotly_chart(
            style_chart(fig, 370),
            use_container_width=True
        )

    st.divider()

    st.subheader("Average Message Length")

    length_stats = (
        df_analysis.groupby("label")["Message Length"]
        .mean()
        .reset_index()
    )

    length_stats["label"] = length_stats["label"].map({
        "ham": "Ham",
        "spam": "Spam"
    })

    fig = px.bar(
        length_stats,
        x="label",
        y="Message Length",
        color="label",
        color_discrete_map={
            "Ham": COLORS["teal"],
            "Spam": COLORS["coral"]
        },
        text_auto=".1f"
    )

    fig.update_xaxes(title="Category")
    fig.update_yaxes(title="Average Characters")

    st.plotly_chart(
        style_chart(fig, 330),
        use_container_width=True
    )

    st.caption(
        "All message distribution and length statistics are calculated from the cleaned dataset."
    )

# =====================================================
# 11. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.title("📈 Machine Learning Performance")
    st.caption("Evaluation of three trained classification algorithms")

    st.metric("Best Model", "Support Vector Machine", "97.78% Accuracy")

    st.divider()

    st.subheader("Complete Model Comparison")

    st.dataframe(
        performance.style.format({
            "Accuracy": "{:.2f}%",
            "Precision": "{:.2f}%",
            "Recall": "{:.2f}%",
            "F1 Score": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Performance Metrics Comparison")

    metric_choice = st.selectbox(
        "Select Metric",
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    )

    fig = px.bar(
        performance,
        x="Model",
        y=metric_choice,
        color="Model",
        color_discrete_sequence=[
            COLORS["blue"],
            COLORS["purple"],
            COLORS["orange"]
        ],
        text=metric_choice
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_yaxes(
        title=f"{metric_choice} (%)",
        range=[0, 110]
    )

    st.plotly_chart(
        style_chart(fig, 370),
        use_container_width=True
    )

    st.divider()

    st.subheader("All Metrics — Grouped Comparison")

    melted = performance.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1 Score"],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[
            COLORS["blue"],
            COLORS["teal"],
            COLORS["purple"],
            COLORS["orange"]
        ]
    )

    fig.update_yaxes(title="Score (%)", range=[0, 110])

    st.plotly_chart(
        style_chart(fig, 430),
        use_container_width=True
    )

    st.divider()

    st.subheader("SVM Confusion Matrix")
    st.caption("Actual results from the 1,034-message test set")

    fig = go.Figure(
        data=go.Heatmap(
            z=confusion_values,
            x=["Predicted Ham", "Predicted Spam"],
            y=["Actual Ham", "Actual Spam"],
            text=[
                ["898", "5"],
                ["18", "113"]
            ],
            texttemplate="%{text}",
            textfont=dict(size=22, color="white"),
            colorscale=[
                [0, "#0F172A"],
                [0.5, "#0369A1"],
                [1, "#10B981"]
            ],
            showscale=True
        )
    )

    st.plotly_chart(
        style_chart(fig, 380),
        use_container_width=True
    )

    st.info(
        "SVM correctly classified 898 Ham and 113 Spam messages. "
        "It produced 5 false positives and 18 false negatives."
    )

# =====================================================
# 12. LIVE SMS DETECTOR
# =====================================================

elif page == "Live SMS Detector":

    st.title("🔍 Live SMS Detection")
    st.caption("Analyze a message in real-time using the trained SVM classifier.")

    message = st.text_area(
        "Enter SMS Message",
        placeholder="Example: Congratulations! You have won a free prize. Click here to claim now...",
        height=150
    )

    if st.button("🚀 Analyze SMS", use_container_width=True):

        if not message.strip():
            st.warning("⚠️ Please enter an SMS message first.")

        else:
            cleaned = clean_text(message)

            if not cleaned:
                st.warning("⚠️ Please enter meaningful text.")

            else:
                transformed = tfidf.transform([cleaned])
                prediction = model.predict(transformed)[0]
                safe_msg = html.escape(message)

                st.divider()
                st.subheader("Analysis Result")

                if prediction == "spam":
                    st.markdown(f"""
                    <div class="result-card-spam">
                        <span class="result-badge-spam">⚠️ HIGH RISK • THREAT DETECTED</span>
                        <div class="result-title-spam">🚨 SPAM MESSAGE DETECTED</div>
                        <p class="result-desc">
                            Our AI classifier has flagged this SMS as <b>suspicious, promotional, or potentially harmful</b>. 
                            Avoid clicking unknown links or sharing personal details.
                        </p>
                        <div class="result-msg-preview">"{safe_msg}"</div>
                    </div>
                    """, unsafe_allow_html=True)

                else:
                    st.markdown(f"""
                    <div class="result-card-ham">
                        <span class="result-badge-ham">✓ VERIFIED • NO THREAT FOUND</span>
                        <div class="result-title-ham">✅ SAFE MESSAGE — HAM</div>
                        <p class="result-desc">
                            Our AI classifier has verified this SMS as a <b>legitimate and safe conversation</b>. 
                            No spam indicators were found.
                        </p>
                        <div class="result-msg-preview">"{safe_msg}"</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.session_state.history.append({
                    "Message": message,
                    "Prediction": prediction.upper()
                })

    st.divider()

    st.subheader("Live Detection Analytics")

    history = st.session_state.history

    if history:

        history_df = pd.DataFrame(history)

        total_predictions = len(history_df)
        live_spam = int((history_df["Prediction"] == "SPAM").sum())
        live_ham = int((history_df["Prediction"] == "HAM").sum())

        c1, c2, c3 = st.columns(3)

        c1.metric("Messages Analyzed", total_predictions)
        c2.metric("Safe (Ham) Detected", live_ham)
        c3.metric("Spam Detected", live_spam)

        left, right = st.columns(2)

        with left:

            fig = px.pie(
                names=["Ham", "Spam"],
                values=[live_ham, live_spam],
                hole=0.65,
                color=["Ham", "Spam"],
                color_discrete_map={
                    "Ham": COLORS["teal"],
                    "Spam": COLORS["coral"]
                }
            )

            fig.update_traces(marker=dict(line=dict(color="#0B0F19", width=3)))

            st.plotly_chart(
                style_chart(fig, 330),
                use_container_width=True
            )

        with right:

            fig = px.bar(
                x=["Ham", "Spam"],
                y=[live_ham, live_spam],
                color=["Ham", "Spam"],
                color_discrete_map={
                    "Ham": COLORS["teal"],
                    "Spam": COLORS["coral"]
                },
                labels={
                    "x": "Prediction",
                    "y": "Number of Messages"
                }
            )

            st.plotly_chart(
                style_chart(fig, 330),
                use_container_width=True
            )

        st.subheader("Prediction History")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        if st.button("🗑️ Clear Prediction History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info(
            "No live predictions yet. Analyze some SMS messages above to generate live analytics."
        )

# =====================================================
# 13. ABOUT SYSTEM
# =====================================================

elif page == "About System":

    st.title("ℹ️ About SMS Intelligence")

    st.subheader(
        "AI-Powered SMS Spam and Suspicious Message Detection System"
    )

    st.write("""
    This project uses Machine Learning and Natural Language Processing
    to classify SMS messages into two categories:

    **Ham:** Legitimate messages.

    **Spam:** Unwanted or suspicious messages.
    """)

    st.divider()

    st.subheader("Technology Stack")

    technologies = [
        "Python",
        "Pandas and NumPy",
        "Scikit-learn",
        "TF-IDF Vectorization",
        "Support Vector Machine",
        "Logistic Regression",
        "Multinomial Naive Bayes",
        "Streamlit",
        "Plotly",
        "Joblib"
    ]

    cols = st.columns(2)

    for i, technology in enumerate(technologies):
        cols[i % 2].success("✓ " + technology)

    st.divider()

    st.subheader("Project Workflow")

    workflow = [
        "Dataset Collection",
        "Data Cleaning and Preprocessing",
        "Exploratory Data Analysis",
        "TF-IDF Feature Extraction",
        "Machine Learning Training",
        "Model Evaluation",
        "SMS Classification",
        "Interactive Dashboard"
    ]

    for i, step in enumerate(workflow, start=1):
        st.write(f"**{i}.** {step}")

    st.divider()

    st.subheader("Best Model")

    st.success(
        "Support Vector Machine — 97.78% Test Accuracy"
    )

    st.caption(
        "This application provides machine-learning predictions, "
        "not a guarantee that a message is safe."
    )

# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.markdown(
    "<center style='color:#64748B; font-size:13px;'>"
    "🛡️ <b>SMS Intelligence</b> | AI-Powered Spam Detection System"
    "<br>Machine Learning & Data Science Project"
    "</center>",
    unsafe_allow_html=True
)