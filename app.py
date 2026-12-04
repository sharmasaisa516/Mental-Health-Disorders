import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
 
 
st.set_page_config(
    page_title="Mental Health Disorder Analysis in India",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
st.markdown(
    """
    <style>
    .stApp {
        background-color: Dark Gray;
    }
    [data-testid="stMetric"] {
        background-color: #EAF4FF;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #C8DFF5;
    }
    [data-testid="stMetric"] * {
        color: #000000 !important;
    }
    .health-card {
        background-color: #EAF4FF;
        padding: 18px 12px;
        border-radius: 12px;
        text-align: center;
        border: 1px solid #C8DFF5;
        min-height: 135px;
        margin-bottom: 10px;
    }
    .health-card h4 {
        color: #000000;
        font-size: 15px;
        margin: 0 0 12px 0;
    }
    .health-card p {
        color: #000000;
        font-size: 19px;
        font-weight: bold;
        margin: 0;
        overflow-wrap: anywhere;
    }
    .health-card span {
        color: #000000;
        font-size: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
 
FEATURES = [
    "Sleep_Hours",
    "Stress_Numeric",
    "Work_Hours",
    "Physical_Activity_Hours",
]
STRESS_MAP = {"Low": 1, "Medium": 2, "High": 3}
 
 

@st.cache_data
def load_data():
    """Load FINAL_DATA.csv or create clearly labelled fictional demo data."""
    csv_path = "FINAL_DATA.csv"
 
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path), False
 
    rng = np.random.default_rng(42)
    rows = 60
    stress_levels = np.resize(np.array(["Low", "Medium", "High"]), rows)
 
    demo_df = pd.DataFrame(
        {
            "State": np.resize(
                np.array(
                    [
                        "Punjab",
                        "Delhi",
                        "Maharashtra",
                        "Tamil Nadu",
                        "Karnataka",
                        "Uttar Pradesh",
                    ]
                ),
                rows,
            ),
            "Type of Mental Disorder": np.resize(
                np.array(
                    [
                        "Anxiety disorders",
                        "Depressive disorders",
                        "Bipolar disorder",
                        "Schizophrenia",
                        "ADHD",
                    ]
                ),
                rows,
            ),
            "New Cases / 100,000": rng.integers(100, 500, rows),
            "Occupation": np.resize(
                np.array(["Student", "Corporate", "Healthcare", "Education", "Sales"]),
                rows,
            ),
            "Stress_Level": stress_levels,
            "Sleep_Hours": rng.uniform(5, 9, rows).round(1),
            "Work_Hours": rng.uniform(2, 12, rows).round(1),
            "Physical_Activity_Hours": rng.uniform(0, 4, rows).round(1),
        }
    )
 
    demo_df["Stress_Numeric"] = demo_df["Stress_Level"].map(STRESS_MAP)
    demo_df["Severity"] = np.where(
        (demo_df["Stress_Numeric"] == 3) & (demo_df["Sleep_Hours"] < 6),
        "High",
        np.where(demo_df["Stress_Numeric"] == 2, "Moderate", "Low"),
    )
    return demo_df, True
 
 
@st.cache_resource
def load_ml_pipeline():
    """Load the trained model, imputer and stress encoder from this app's folder."""
    import joblib

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    model_path = os.path.join(model_dir, "model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    encoder_path = os.path.join(model_dir, "encoders.pkl")

    required_files = [model_path, scaler_path, encoder_path]
    missing_files = [path for path in required_files if not os.path.isfile(path)]
    if missing_files:
        missing_names = ", ".join(os.path.basename(path) for path in missing_files)
        return None, None, None, (
            f"Missing file(s): {missing_names}. Put all three files inside: {model_dir}"
        )

    try:
        saved_model = joblib.load(model_path)
        saved_scaler = joblib.load(scaler_path)
        saved_encoder = joblib.load(encoder_path)
        return saved_model, saved_scaler, saved_encoder, None
    except Exception as joblib_error:
        try:
            with open(model_path, "rb") as file:
                saved_model = pickle.load(file)
            with open(scaler_path, "rb") as file:
                saved_scaler = pickle.load(file)
            with open(encoder_path, "rb") as file:
                saved_encoder = pickle.load(file)
            return saved_model, saved_scaler, saved_encoder, None
        except Exception as pickle_error:
            return None, None, None, (
                "Could not read the saved model files. "
                f"joblib error: {joblib_error}; pickle error: {pickle_error}"
            )


def prepare_data(data):
    """Create numeric stress values if the dataset has text stress labels."""
    data = data.copy()
 
    if "Stress_Numeric" not in data.columns and "Stress_Level" in data.columns:
        data["Stress_Numeric"] = data["Stress_Level"].map(STRESS_MAP)
        data["Stress_Numeric"] = data["Stress_Numeric"].fillna(
            pd.to_numeric(data["Stress_Level"], errors="coerce")
        )
 
    return data
 
 
def get_numeric_features(data):
    """Return the model features in the required order."""
    data = prepare_data(data)
    features = pd.DataFrame(index=data.index)
 
    for column in FEATURES:
        if column in data.columns:
            features[column] = pd.to_numeric(data[column], errors="coerce")
        else:
            features[column] = np.nan
 
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median()).fillna(0)
    return features[FEATURES]
 
 
def show_empty_column_message(column_name):
    st.info(f"This chart needs a **{column_name}** column in your dataset.")
 
 

df, using_demo_data = load_data()
df = prepare_data(df)
model, scaler, encoder, model_load_error = load_ml_pipeline()
 
 

st.sidebar.title("🧠 Mental Health Disorders")
st.sidebar.caption("Mental Health Disorder Analysis Project")
st.sidebar.caption(
    "Built with Python, Streamlit, Pandas, NumPy, Plotly and Scikit-learn"
)
 
uploaded_file = st.sidebar.file_uploader("Upload a CSV dataset", type=["csv"])
if uploaded_file is not None:
    try:
        df = prepare_data(pd.read_csv(uploaded_file))
        using_demo_data = False
        st.sidebar.success("Uploaded dataset loaded")
    except Exception as error:
        st.sidebar.error(f"Could not read this CSV: {error}")
 
pages = [
    "🏠 Home & Project Overview",
    "📁 Dataset Explorer",
    "📊 Data Analytics",
    "🔎 Advanced Analysis",
    "🤖 ML Risk Assessment",
    "🌱 Future Scope & Solutions",
    "🏥 Care Navigator",
    "🛡️ Crisis & Emergency Safety",
    "ℹ️ About & Resources",
]
page = st.sidebar.radio("Navigation Menu", pages, key="page_nav")
 
st.sidebar.divider()
st.sidebar.subheader("🚨 Need support now?")
st.sidebar.error("Tele-MANAS: **14416** (India, 24/7 mental-health support)")
st.sidebar.caption("This project is educational and does not diagnose mental-health conditions.")
 
if using_demo_data:
    st.warning(
        "Demo data is being shown because FINAL_DATA.csv was not found. "
        "These generated example rows are fictional and are not real Indian population statistics."
    )
 
 

if page == "🏠 Home & Project Overview":
    import html

    def go_to(target_page):
        """Button callback: switch the sidebar navigation to another page."""
        st.session_state["page_nav"] = target_page

    # 1. Crisis banner + warm welcome
    st.error(
        "🚨 In distress right now? Call **Tele-MANAS 14416** (24/7) or **112** (emergency)."
    )
    st.title("🧠 You're not alone. Take one small step today.")
    st.write(
        "This app helps you understand how you're feeling, build healthy habits, and "
        "find professional support. It is a support and education tool, not a diagnosis."
    )
    st.caption(
        "We don't ask for your name, and nothing you enter on this page is saved."
    )

    st.divider()

    # 2. Mood check-in
    st.subheader("💬 How are you feeling today?")
    mood = st.radio(
        "Pick the one closest to how you feel",
        ["😞 Very low", "😕 Low", "😐 Okay", "🙂 Good", "😊 Great"],
        index=None,
        horizontal=True,
        label_visibility="collapsed",
    )
    mood_replies = {
        "😞 Very low": (
            "I'm sorry today feels so heavy. You don't have to handle it alone. "
            "Please consider talking to someone you trust, or call **Tele-MANAS 14416** "
            "(24/7). The breathing exercise on the *Crisis & Emergency Safety* page can "
            "help you settle for a few minutes."
        ),
        "😕 Low": (
            "Thank you for checking in. A low day is hard. Try a short walk, a glass of "
            "water, or a few slow breaths, and consider telling someone you trust how you feel."
        ),
        "😐 Okay": (
            "An okay day is fine. Small habits, like some daylight, movement and a "
            "regular bedtime, help keep it steady."
        ),
        "🙂 Good": "Glad to hear it. Notice what helped today so you can repeat it.",
        "😊 Great": "Wonderful. Enjoy it, and keep up the habits that are working for you.",
    }
    if mood is not None:
        st.info(mood_replies[mood])
    st.caption("This check-in is for reflection only. It is not a test or a diagnosis.")

    st.divider()

    # 3. What do you need today?
    st.subheader("🧭 What do you need today?")
    n1, n2, n3, n4 = st.columns(4)
    n1.button(
        "🫁 Calm down now",
        use_container_width=True,
        on_click=go_to,
        args=("🛡️ Crisis & Emergency Safety",),
    )
    n2.button(
        "📝 Check my lifestyle",
        use_container_width=True,
        on_click=go_to,
        args=("🤖 ML Risk Assessment",),
    )
    n3.button(
        "🏥 Find a professional",
        use_container_width=True,
        on_click=go_to,
        args=("🏥 Care Navigator",),
    )
    n4.button(
        "📚 Learn and find solutions",
        use_container_width=True,
        on_click=go_to,
        args=("🌱 Future Scope & Solutions",),
    )

    st.divider()

    # 4. Reassuring facts
    st.subheader("🌿 Good to know")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            """
            <div class="health-card">
                <h4>👥 You are not alone</h4>
                <p>About 1 in 7 Indians</p>
                <span>live with a mental-health condition</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="health-card">
                <h4>✅ Treatment works</h4>
                <p>Most anxiety and depression</p>
                <span>respond well to treatment</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="health-card">
                <h4>📞 Help is available</h4>
                <p>Tele-MANAS 14416</p>
                <span>24/7 mental-health support</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption(
        "Figures are approximate (ICMR / Lancet Psychiatry 2017). Check the latest "
        "official reports before quoting them."
    )

    st.divider()

    # 5. When to reach out
    st.subheader("🤝 When to reach out")
    st.markdown(
        "- Feeling sad, empty, anxious or irritable for **more than two weeks**\n"
        "- Big changes in sleep or appetite\n"
        "- Pulling away from friends and family\n"
        "- Feeling hopeless, or having thoughts of harming yourself"
    )
    st.caption(
        "These signs do not prove a disorder, but they are a good reason to talk to someone."
    )
    st.button(
        "💬 Talk to someone",
        on_click=go_to,
        args=("🏥 Care Navigator",),
    )

    st.divider()

    # 6. Project / researcher material (moved down)
    disorder_column = "Type of Mental Disorder"
    if disorder_column in df.columns:
        top_disorders = df[disorder_column].dropna().astype(str).value_counts().head(3)
    else:
        top_disorders = pd.Series(dtype=int)
 
   
    if "Sleep_Hours" in df.columns:
        sleep_values = pd.to_numeric(df["Sleep_Hours"], errors="coerce")
        avg_sleep = sleep_values.mean()
        sleep_value = f"{avg_sleep:.1f} hours" if pd.notna(avg_sleep) else "N/A"
    else:
        sleep_value = "N/A"
 
   
    if "Stress_Level" in df.columns:
        high_stress = (
            df["Stress_Level"].astype(str).str.strip().str.lower() == "high"
        ).sum()
    elif "Stress_Numeric" in df.columns:
        high_stress = (
            pd.to_numeric(df["Stress_Numeric"], errors="coerce") == 3
        ).sum()
    else:
        high_stress = 0
 
    with st.expander("📊 From the dataset (for researchers)"):
        st.subheader("📊 Mental Health Highlights")
        cards = st.columns(5)
 
        for i in range(3):
            with cards[i]:
                if i < len(top_disorders):
                    disorder_name = html.escape(str(top_disorders.index[i]))
                    disorder_count = int(top_disorders.iloc[i])
                else:
                    disorder_name = "Not available"
                    disorder_count = 0
 
                st.markdown(
                    f"""
                    <div class="health-card">
                        <h4>🏆 Top Disorder #{i + 1}</h4>
                        <p>{disorder_name}</p>
                        <span>{disorder_count:,} records</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
 
        with cards[3]:
            st.markdown(
                f"""
                <div class="health-card">
                    <h4>😴 Average Sleep</h4>
                    <p>{sleep_value}</p>
                    <span>Per day</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
 
        with cards[4]:
            st.markdown(
                f"""
                <div class="health-card">
                    <h4>⚡ High Stress</h4>
                    <p>{int(high_stress):,}</p>
                    <span>Records</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
 
        st.caption(
            "Disorder counts represent records in this dataset, not confirmed diagnoses "
            "or population prevalence."
        )
 
    with st.expander("ℹ️ About this project"):
        st.subheader("Mental Health Disorder Analysis in India")
        st.write(
            "This project explores a dataset, displays charts, and optionally uses a saved "
            "machine-learning model to demonstrate a prediction workflow. It also explains how "
            "people face mental-health problems today, what the future scope is, and what "
            "practical solutions can help."
        )
 
        st.subheader("🛠️ Technology Stack")
        t1, t2, t3 = st.columns(3)
        t1.info("**Core tools**\n\n- Python\n- VS Code\n- Git / GitHub")
        t2.success("**Data and ML**\n\n- Pandas and NumPy\n- Scikit-learn\n- Pickle model files")
        t3.warning("**Application and charts**\n\n- Streamlit\n- Plotly Express\n- Interactive dashboards")
 
        st.subheader("🧭 Pages in this project")
        st.markdown(
            "1. **Dataset Explorer:** inspect rows, columns, missing values and duplicates.\n"
            "2. **Data Analytics:** view category charts and numeric distributions.\n"
            "3. **Advanced Analysis:** explore correlations and relationships.\n"
            "4. **ML Risk Assessment:** test a saved model if model files are available.\n"
            "5. **Future Scope & Solutions:** how people face this problem today, where things "
            "are heading, and practical ways to overcome it.\n"
            "6. **Care Navigator:** find general support resources.\n"
            "7. **Crisis & Emergency Safety:** view support contacts and a breathing guide."
        )
        st.caption(
            "Do not interpret demo data or a model prediction as a diagnosis or a reliable "
            "estimate of personal risk."
        )
 
 
elif page == "📁 Dataset Explorer":
    st.title("📁 Dataset Explorer")
    st.write("Preview your data and check its basic quality.")
 
    top = st.columns(3)
    top[0].metric("Rows", len(df))
    top[1].metric("Columns", len(df.columns))
    top[2].metric("Duplicate Rows", int(df.duplicated().sum()))
 
    st.subheader("Dataset Preview")
    if len(df) > 0:
        max_rows = max(5, min(100, len(df)))
        default_rows = min(10, max_rows)
        rows_to_show = st.slider(
            "Number of rows to display", 5, max_rows, default_rows
        )
        st.dataframe(df.head(rows_to_show), use_container_width=True)
    else:
        st.info("The dataset is empty.")
 
    tab1, tab2, tab3 = st.tabs(
        ["Column information", "Missing values", "Duplicates"]
    )
 
    with tab1:
        info_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Data type": [str(dtype) for dtype in df.dtypes],
                "Non-missing values": [
                    int(df[column].notna().sum()) for column in df.columns
                ],
            }
        )
        st.dataframe(info_df, use_container_width=True)
 
    with tab2:
        missing_df = df.isna().sum().reset_index()
        missing_df.columns = ["Column", "Missing values"]
        st.dataframe(missing_df, use_container_width=True)
 
    with tab3:
        st.write(f"Duplicate rows found: **{int(df.duplicated().sum())}**")
        if df.duplicated().any():
            st.dataframe(df[df.duplicated(keep=False)], use_container_width=True)
        else:
            st.success("No duplicate rows found.")
 
    st.download_button(
        "⬇️ Download current dataset as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="mental_health_dataset.csv",
        mime="text/csv",
    )

elif page == "📊 Data Analytics":
    st.title("📊 Data Analytics Dashboard")
    st.write("Use these charts to understand the columns in the selected dataset.")
    st.caption(
        "Counts show records in this file, not numbers of people. The data may not represent "
        "everyone in India, and nothing here is a diagnosis."
    )

    disorder_col = "Type of Mental Disorder"
    rate_col = "New Cases / 100,000"
    # Chart colours (calm teal / navy / sand palette)
    chart_colors = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#457B9D", "#8AB17D", "#6D597A"]
    stress_colors = {"Low": "#2A9D8F", "Medium": "#E9C46A", "High": "#264653"}
    base_color = "#2A9D8F"
    numeric_color = "#7B5EA7"  # purple for the numeric distribution and box plot
    stress_order = ["Low", "Medium", "High"]
    pretty_names = {
        "Sleep_Hours": "Sleep hours (per day)",
        "Work_Hours": "Work hours (per day)",
        "Physical_Activity_Hours": "Physical activity hours (per day)",
        "Stress_Numeric": "Stress (1 = Low, 3 = High)",
        "Stress_Level": "Stress level",
        "New Cases / 100,000": "New cases per 100,000",
    }

    def pretty(column):
        return pretty_names.get(column, str(column).replace("_", " "))

    def mean_of(frame, column):
        if column not in frame.columns:
            return np.nan
        return pd.to_numeric(frame[column], errors="coerce").mean()

    def high_stress_pct(frame):
        if "Stress_Level" in frame.columns:
            valid = frame["Stress_Level"].dropna()
            if valid.empty:
                return np.nan
            return (valid.astype(str).str.strip().str.lower() == "high").mean() * 100
        if "Stress_Numeric" in frame.columns:
            valid = pd.to_numeric(frame["Stress_Numeric"], errors="coerce").dropna()
            return (valid == 3).mean() * 100 if len(valid) else np.nan
        return np.nan

    def reset_analytics_filters():
        for filter_key in ("da_state", "da_disorder", "da_occupation", "da_stress"):
            if filter_key in st.session_state:
                del st.session_state[filter_key]

    if df.empty:
        st.info("The dataset is empty.")
        st.stop()

    # ---------- Filters ----------
    st.subheader("🎛️ Filters")
    filter_specs = [
        ("State", "State", "da_state"),
        (disorder_col, "Disorder", "da_disorder"),
        ("Occupation", "Occupation", "da_occupation"),
        ("Stress_Level", "Stress level", "da_stress"),
    ]
    filter_slots = st.columns(len(filter_specs))
    analytics_df = df
    active_filters = []
    missing_filters = []

    for slot, (column, label, key) in zip(filter_slots, filter_specs):
        if column not in df.columns:
            missing_filters.append(column)
            continue
        options = sorted(df[column].dropna().astype(str).unique().tolist())
        if column == "Stress_Level":
            options = sorted(
                options,
                key=lambda v: stress_order.index(v.strip().title())
                if v.strip().title() in stress_order
                else 99,
            )
        chosen = slot.multiselect(label, options, key=key, placeholder="All")
        if chosen:
            analytics_df = analytics_df[analytics_df[column].astype(str).isin(chosen)]
            active_filters.append(f"{label}: {', '.join(chosen)}")

    if len(missing_filters) < len(filter_specs):
        st.button("↺ Reset filters", on_click=reset_analytics_filters)
    if missing_filters:
        st.caption(
            "Some filters are hidden because the dataset has no "
            + ", ".join(f"'{c}'" for c in missing_filters)
            + " column."
        )
    st.caption(
        "Active filters: "
        + ("; ".join(active_filters) if active_filters else "none (showing all records)")
    )
    filters_active = bool(active_filters)

    if analytics_df.empty:
        st.warning(
            "No records match these filters. Try removing a filter or press Reset filters."
        )
        st.stop()
    if len(analytics_df) < 30:
        st.warning(
            f"Small sample: only {len(analytics_df)} records match. "
            "Interpret these charts with care."
        )

    # ---------- Real rates: average new cases per 100,000 ----------
    has_rate = (
        rate_col in analytics_df.columns
        and pd.to_numeric(analytics_df[rate_col], errors="coerce").notna().any()
    )
    rate_values = (
        pd.to_numeric(analytics_df[rate_col], errors="coerce") if has_rate else None
    )

    def rate_table(group_col, label):
        table = (
            analytics_df.assign(_rate=rate_values)
            .dropna(subset=[group_col, "_rate"])
            .groupby(group_col)["_rate"]
            .agg(["mean", "size"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        table.columns = [label, "Average new cases per 100,000", "Records in this file"]
        table["Average new cases per 100,000"] = table["Average new cases per 100,000"].round(1)
        return table

    disorder_rates = (
        rate_table(disorder_col, "Disorder")
        if has_rate and disorder_col in analytics_df.columns
        else pd.DataFrame()
    )

    # ---------- Key takeaways ----------
    takeaways = []
    if not disorder_rates.empty:
        top_row = disorder_rates.iloc[0]
        takeaways.append(
            f"**{top_row['Disorder']}** has the highest average rate in this view "
            f"({top_row['Average new cases per 100,000']:.1f} new cases per 100,000)."
        )
    elif disorder_col in analytics_df.columns and not analytics_df[disorder_col].dropna().empty:
        top_name = analytics_df[disorder_col].astype(str).value_counts().index[0]
        top_count = int(analytics_df[disorder_col].astype(str).value_counts().iloc[0])
        takeaways.append(
            f"**{top_name}** is the most frequent category in this view ({top_count:,} records)."
        )
    sleep_avg = mean_of(analytics_df, "Sleep_Hours")
    if pd.notna(sleep_avg):
        takeaways.append(f"Average sleep is **{sleep_avg:.1f} hours** per day.")
    high_share = high_stress_pct(analytics_df)
    if pd.notna(high_share):
        takeaways.append(f"About **{high_share:.0f}%** of records report high stress.")
    if takeaways:
        st.info(
            "**Key takeaways for the records in view**\n\n"
            + "\n".join(f"- {line}" for line in takeaways)
        )

    # ---------- Metric cards (with change versus the whole dataset) ----------
    def show_metric(slot, label, value, overall, fmt, unit="", delta_unit=None, help_text=None):
        if pd.isna(value):
            slot.metric(label, "N/A", help=help_text)
            return
        delta = None
        if filters_active and pd.notna(overall):
            shown_unit = unit if delta_unit is None else delta_unit
            delta = f"{value - overall:+{fmt}}{shown_unit} vs overall"
        slot.metric(
            label, f"{value:{fmt}}{unit}", delta=delta, delta_color="off", help=help_text
        )

    row1 = st.columns(3)
    row1[0].metric(
        "Records in view",
        f"{len(analytics_df):,}",
        delta=f"{len(analytics_df) - len(df):+,} vs all records" if filters_active else None,
        delta_color="off",
        help="Number of rows in this file that match the filters. Not a count of people.",
    )
    show_metric(
        row1[1], "Average stress", mean_of(analytics_df, "Stress_Numeric"),
        mean_of(df, "Stress_Numeric"), ".2f",
        help_text="1 = Low, 2 = Medium, 3 = High",
    )
    show_metric(
        row1[2], "High-stress share", high_stress_pct(analytics_df),
        high_stress_pct(df), ".1f", unit="%", delta_unit=" pts",
        help_text="Share of records with a High stress level.",
    )
    row2 = st.columns(3)
    show_metric(
        row2[0], "Average sleep", mean_of(analytics_df, "Sleep_Hours"),
        mean_of(df, "Sleep_Hours"), ".1f", unit=" h",
    )
    show_metric(
        row2[1], "Average work hours", mean_of(analytics_df, "Work_Hours"),
        mean_of(df, "Work_Hours"), ".1f", unit=" h",
    )
    show_metric(
        row2[2], "Average physical activity", mean_of(analytics_df, "Physical_Activity_Hours"),
        mean_of(df, "Physical_Activity_Hours"), ".1f", unit=" h",
    )

    # ---------- Real rates tables ----------
    st.divider()
    st.subheader("📈 Average new cases per 100,000")
    if has_rate:
        rate_left, rate_right = st.columns(2)
        for slot, group_col, label in (
            (rate_left, disorder_col, "Disorder"),
            (rate_right, "State", "State"),
        ):
            if group_col in analytics_df.columns:
                slot.markdown(f"**By {label.lower()}**")
                slot.dataframe(
                    rate_table(group_col, label), use_container_width=True, hide_index=True
                )
            else:
                slot.info(f"This table needs a '{group_col}' column.")
        st.caption(
            "Averages are taken over the records in this file. 'Records in this file' shows how "
            "many rows each average is based on."
        )
    else:
        st.info("This section needs a 'New Cases / 100,000' column in your dataset.")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Disorder category distribution")
        if "Type of Mental Disorder" in analytics_df.columns:
            import plotly.graph_objects as go

            sun_df = analytics_df.dropna(subset=["Type of Mental Disorder"]).copy()
            sun_df["Disorder"] = sun_df["Type of Mental Disorder"].astype(str)
            sun_df["_rate"] = rate_values if has_rate else np.nan
            use_state = "State" in sun_df.columns
            if use_state:
                sun_df = sun_df.dropna(subset=["State"])
                sun_df["State"] = sun_df["State"].astype(str)

            if sun_df.empty:
                st.info("No disorder category values are available.")
            else:
                # ---------- Options ----------
                if use_state:
                    state_counts = sun_df["State"].value_counts()
                    max_states = int(min(len(state_counts), 15))
                    if max_states >= 3:
                        n_states = st.slider(
                            "Number of states to show",
                            2,
                            max_states,
                            min(5, max_states),
                            key="da_sun_states",
                            help="States with the most records are shown first.",
                        )
                    else:
                        n_states = max_states
                    shown_states = state_counts.head(n_states).index.tolist()
                    sun_df = sun_df[sun_df["State"].isin(shown_states)]
                    group_cols = ["State", "Disorder"]
                else:
                    group_cols = ["Disorder"]

                show_rate = bool(has_rate and sun_df["_rate"].notna().any())
                color_by_rate = False
                if show_rate:
                    color_by_rate = (
                        st.radio(
                            "Color slices by",
                            ["Category", "Average new cases per 100,000"],
                            horizontal=True,
                            key="da_sun_color",
                        )
                        == "Average new cases per 100,000"
                    )

                # ---------- Numbers behind the chart ----------
                total_records = len(sun_df)
                combos = (
                    sun_df.groupby(group_cols)["_rate"]
                    .agg(Records="size", Average="mean")
                    .reset_index()
                )

                def fmt_avg(value):
                    return f"{value:,.1f}" if pd.notna(value) else "n/a"

                nodes = []  # (id, label, parent, records, average rate)
                if use_state:
                    state_stats = (
                        sun_df.groupby("State")["_rate"]
                        .agg(Records="size", Average="mean")
                        .reindex(shown_states)
                    )
                    for state_name, state_row in state_stats.iterrows():
                        nodes.append(
                            (f"s::{state_name}", state_name, "", int(state_row["Records"]), state_row["Average"])
                        )
                    for row in combos.itertuples(index=False):
                        nodes.append(
                            (
                                f"s::{row.State}|d::{row.Disorder}",
                                row.Disorder,
                                f"s::{row.State}",
                                int(row.Records),
                                row.Average,
                            )
                        )
                else:
                    for row in combos.itertuples(index=False):
                        nodes.append(
                            (f"d::{row.Disorder}", row.Disorder, "", int(row.Records), row.Average)
                        )

                hover_text = (
                    "<b>%{label}</b><br>Records: %{value:,}"
                    "<br>Share of records shown: %{customdata[0]}%"
                )
                if show_rate:
                    hover_text += "<br>Average new cases per 100,000: %{customdata[1]}"
                hover_text += "<extra></extra>"

                sunburst_trace = go.Sunburst(
                    ids=[n[0] for n in nodes],
                    labels=[n[1] for n in nodes],
                    parents=[n[2] for n in nodes],
                    values=[n[3] for n in nodes],
                    branchvalues="total",
                    customdata=[
                        [f"{n[3] / total_records * 100:.1f}", fmt_avg(n[4])] for n in nodes
                    ],
                    hovertemplate=hover_text,
                    textinfo="label+value+percent root",
                    insidetextorientation="radial",
                )
                if color_by_rate:
                    rate_averages = [n[4] for n in nodes]
                    fallback_rate = float(np.nanmean(rate_averages))
                    sunburst_trace.update(
                        marker=dict(
                            colors=[a if pd.notna(a) else fallback_rate for a in rate_averages],
                            colorscale=[[0, "#E9F5F3"], [1, "#264653"]],
                            showscale=True,
                            colorbar=dict(title="Avg new cases<br>per 100,000"),
                        )
                    )

                sun_fig = go.Figure(sunburst_trace)
                sun_fig.update_layout(
                    sunburstcolorway=chart_colors,
                    extendsunburstcolors=True,
                    height=500,
                    margin=dict(t=60, l=0, r=0, b=0),
                    title=(
                        f"Records by top {len(shown_states)} state{'s' if len(shown_states) != 1 else ''} and disorder"
                        if use_state
                        else "Records by disorder"
                    ),
                )
                st.plotly_chart(sun_fig, use_container_width=True)

                # ---------- Plain-language summary + table ----------
                biggest_combo = combos.loc[combos["Records"].idxmax()]
                combo_share = biggest_combo["Records"] / total_records * 100
                if use_state:
                    top_state = state_stats["Records"].idxmax()
                    top_state_records = int(state_stats.loc[top_state, "Records"])
                    st.write(
                        f"**{top_state}** has the most records here ({top_state_records:,}, "
                        f"{top_state_records / total_records * 100:.0f}% of those shown). The largest "
                        f"single slice is **{biggest_combo['Disorder']}** in **{biggest_combo['State']}** "
                        f"({int(biggest_combo['Records']):,} records, {combo_share:.0f}%)."
                    )
                else:
                    st.write(
                        f"**{biggest_combo['Disorder']}** is the largest category "
                        f"({int(biggest_combo['Records']):,} records, {combo_share:.0f}%)."
                    )

                numbers_table = combos.sort_values("Records", ascending=False).copy()
                numbers_table["Share of records shown (%)"] = (
                    numbers_table["Records"] / total_records * 100
                ).round(1)
                if show_rate:
                    numbers_table["Average new cases per 100,000"] = numbers_table["Average"].round(1)
                numbers_table = numbers_table.drop(columns=["Average"])
                with st.expander("See the numbers behind this chart"):
                    st.dataframe(numbers_table, use_container_width=True, hide_index=True)

                st.caption(
                    "Slice size is the number of records in this file, not people. Hover over a "
                    "slice for details and click a state to zoom in."
                )
        else:
            show_empty_column_message("Type of Mental Disorder")

    with right:
        st.subheader("Occupation and stress")
        if "Occupation" in analytics_df.columns and "Stress_Level" in analytics_df.columns:
            chart_df = analytics_df.dropna(subset=["Occupation", "Stress_Level"])
            fig = px.histogram(
                chart_df,
                x="Occupation",
                color="Stress_Level",
                barmode="group",
                color_discrete_map=stress_colors,
                color_discrete_sequence=chart_colors,
                title="Stress categories by occupation",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("This chart needs both 'Occupation' and 'Stress_Level' columns.")

    # ---------- Numeric explorer ----------
    numeric_columns = [
        c for c in analytics_df.select_dtypes(include=np.number).columns if c != "Stress_Numeric"
    ]
    if numeric_columns:
        st.subheader("Numeric column distribution")
        selected_numeric = st.selectbox(
            "Choose a numeric column", numeric_columns, format_func=pretty
        )
        split_options = [
            c
            for c in analytics_df.select_dtypes(exclude=np.number).columns
            if analytics_df[c].nunique() <= 15
        ]
        split_by = st.selectbox(
            "Split the box plot by (optional)",
            ["None"] + split_options,
            format_func=lambda c: "None" if c == "None" else pretty(c),
        )
        import plotly.graph_objects as go

        axis_labels = {selected_numeric: pretty(selected_numeric)}
        if split_by != "None":
            axis_labels[split_by] = pretty(split_by)

        numeric_series = (
            pd.to_numeric(analytics_df[selected_numeric], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        if numeric_series.empty:
            st.info(f"There are no usable values for {pretty(selected_numeric)} in this view.")
        else:
            def fmt_num(value):
                return f"{value:,.1f}" if abs(value) >= 100 else f"{value:,.2f}"

            q1_value, q3_value = numeric_series.quantile([0.25, 0.75])
            iqr_value = q3_value - q1_value
            mean_value = numeric_series.mean()
            median_value = numeric_series.median()
            outlier_count = int(
                (
                    (numeric_series < q1_value - 1.5 * iqr_value)
                    | (numeric_series > q3_value + 1.5 * iqr_value)
                ).sum()
            )

            # ---------- Quick numbers for the selected column ----------
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Mean", fmt_num(mean_value), help="The average of all values in view.")
            s2.metric("Median", fmt_num(median_value), help="The middle value: half the records are below it.")
            s3.metric(
                "Middle 50% of records",
                f"{fmt_num(q1_value)} to {fmt_num(q3_value)}",
                help="From the 25th to the 75th percentile (the box in the box plot).",
            )
            s4.metric(
                "Lowest to highest",
                f"{fmt_num(numeric_series.min())} to {fmt_num(numeric_series.max())}",
            )
            s5.metric(
                "Unusual values",
                f"{outlier_count:,}",
                help="Values more than 1.5 × the box height beyond the box (the usual box-plot rule).",
            )

            # ---------- Chart options ----------
            o1, o2, o3 = st.columns(3)
            show_as_percent = (
                o1.radio(
                    "Show distribution as",
                    ["Number of records", "Percent of records"],
                    horizontal=True,
                )
                == "Percent of records"
            )
            n_bins = o2.slider(
                "Number of bins (bars)",
                5,
                60,
                int(min(30, max(8, numeric_series.nunique()))),
                help="More bins show finer detail; fewer bins show the overall shape.",
            )
            show_curve = o3.checkbox("Show smooth curve", value=True)
            show_points = o3.checkbox(
                "Show every record on the box plot", value=len(numeric_series) <= 500
            )

            l1, l2 = st.columns(2)

            # ---------- Distribution chart ----------
            hist_fig = px.histogram(
                numeric_series.to_frame(name=selected_numeric),
                x=selected_numeric,
                nbins=n_bins,
                histnorm="percent" if show_as_percent else None,
                labels=axis_labels,
                color_discrete_sequence=[numeric_color],
                opacity=0.85,
                title=f"Distribution of {pretty(selected_numeric)}",
            )
            hist_fig.update_traces(marker_line_color="white", marker_line_width=1)

            if show_curve and numeric_series.nunique() > 1 and len(numeric_series) >= 5:
                curve_values = numeric_series.to_numpy(dtype=float)
                if len(curve_values) > 5000:
                    curve_values = np.random.default_rng(0).choice(curve_values, 5000, replace=False)
                spread = curve_values.std(ddof=1)
                robust_spread = (
                    np.subtract(*np.percentile(curve_values, [75, 25])) / 1.34
                )
                bandwidth = (
                    0.9
                    * (min(spread, robust_spread) if robust_spread > 0 else spread)
                    * len(curve_values) ** (-0.2)
                )
                if bandwidth > 0:
                    curve_x = np.linspace(curve_values.min(), curve_values.max(), 200)
                    density = np.exp(
                        -0.5 * ((curve_x[:, None] - curve_values[None, :]) / bandwidth) ** 2
                    ).sum(axis=1) / (len(curve_values) * bandwidth * np.sqrt(2 * np.pi))
                    bin_width = (curve_values.max() - curve_values.min()) / n_bins
                    curve_scale = bin_width * (100 if show_as_percent else len(numeric_series))
                    hist_fig.add_trace(
                        go.Scatter(
                            x=curve_x,
                            y=density * curve_scale,
                            mode="lines",
                            name="Smooth curve",
                            line=dict(color="#264653", width=3),
                            hoverinfo="skip",
                        )
                    )

            hist_fig.add_vline(
                x=mean_value,
                line_dash="dash",
                line_color="#264653",
                annotation_text=f"Mean {fmt_num(mean_value)}",
                annotation_position="top right",
            )
            hist_fig.add_vline(
                x=median_value,
                line_dash="dot",
                line_color="#F4A261",
                annotation_text=f"Median {fmt_num(median_value)}",
                annotation_position="top left",
            )
            hist_fig.update_layout(
                showlegend=False,
                bargap=0.04,
                height=440,
                yaxis_title="Percent of records" if show_as_percent else "Number of records",
                xaxis_title=pretty(selected_numeric),
                margin=dict(t=70),
            )
            l1.plotly_chart(hist_fig, use_container_width=True)

            # ---------- Box plot ----------
            points_mode = "all" if show_points else "outliers"
            if split_by == "None":
                box_fig = px.box(
                    numeric_series.to_frame(name=selected_numeric),
                    x=selected_numeric,
                    points=points_mode,
                    labels=axis_labels,
                    color_discrete_sequence=[numeric_color],
                    title=f"Box plot of {pretty(selected_numeric)}",
                )
                box_fig.update_yaxes(showticklabels=False, title=None)
                box_fig.update_layout(xaxis_title=pretty(selected_numeric))
            else:
                box_df = analytics_df[[selected_numeric, split_by]].copy()
                box_df[selected_numeric] = pd.to_numeric(box_df[selected_numeric], errors="coerce")
                box_df = box_df.replace([np.inf, -np.inf], np.nan).dropna()
                box_df[split_by] = box_df[split_by].astype(str)
                group_sizes = box_df[split_by].value_counts()
                group_medians = box_df.groupby(split_by)[selected_numeric].median().sort_values()
                box_df["_group"] = box_df[split_by].map(
                    lambda name: f"{name} (n={group_sizes[name]})"
                )
                group_order = [f"{name} (n={group_sizes[name]})" for name in group_medians.index]
                box_fig = px.box(
                    box_df,
                    x="_group",
                    y=selected_numeric,
                    color="_group",
                    category_orders={"_group": group_order},
                    points=points_mode,
                    labels={"_group": pretty(split_by), selected_numeric: pretty(selected_numeric)},
                    color_discrete_sequence=chart_colors,
                    title=f"Box plot of {pretty(selected_numeric)} by {pretty(split_by)}",
                )
                box_fig.update_layout(
                    xaxis_title=f"{pretty(split_by)} (sorted by median, n = number of records)",
                    yaxis_title=pretty(selected_numeric),
                    xaxis_tickangle=-30 if len(group_order) > 4 else 0,
                )
            box_fig.update_traces(
                boxmean=True,
                jitter=0.4,
                pointpos=0,
                marker=dict(size=5, opacity=0.5),
                line=dict(width=2),
            )
            box_fig.update_layout(showlegend=False, height=440, margin=dict(t=70))
            l2.plotly_chart(box_fig, use_container_width=True)

            st.caption(
                "How to read these: the bars count how many records fall in each range. The dashed "
                "line is the mean and the dotted line is the median. In the box plot, the box holds "
                "the middle 50% of records, the line inside it is the median, the dashed line is "
                "the mean, and dots beyond the whiskers are unusual values."
            )

        st.subheader("Summary statistics")
        st.dataframe(
            analytics_df[numeric_columns].describe().T.round(2).rename(index=pretty),
            use_container_width=True,
        )
    else:
        st.info("No numeric columns are available for analysis.")


elif page == "🔎 Advanced Analysis":
    st.title("🔎 Advanced Data Analysis")
    numeric_df = df.select_dtypes(include=np.number)
 
    if len(numeric_df.columns) >= 2:
        st.subheader("Correlation heatmap")
        corr = numeric_df.corr(numeric_only=True)
        heatmap = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            title="Correlation between numeric columns",
            color_continuous_scale="RdBu_r",
        )
        st.plotly_chart(heatmap, use_container_width=True)
 
        st.subheader("Relationship between two columns")
        x_col, y_col = st.columns(2)
        x_value = x_col.selectbox("X-axis", numeric_df.columns, index=0)
        y_options = [
            column for column in numeric_df.columns if column != x_value
        ] or list(numeric_df.columns)
        y_value = y_col.selectbox("Y-axis", y_options, index=0)
 
        categorical_columns = df.select_dtypes(exclude=np.number).columns.tolist()
        color_value = None
        if categorical_columns:
            color_choice = st.selectbox(
                "Color points by category (optional)",
                ["No category"] + categorical_columns,
            )
            if color_choice != "No category":
                color_value = color_choice
 
        fig = px.scatter(
            df,
            x=x_value,
            y=y_value,
            color=color_value,
            title=f"{x_value} vs {y_value}",
            hover_data=categorical_columns[:3],
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("At least two numeric columns are needed for correlation and scatter plots.")
 
    st.subheader("Filter records")
    filter_columns = df.select_dtypes(exclude=np.number).columns.tolist()
    if filter_columns:
        filter_column = st.selectbox("Choose a category column", filter_columns)
        category_values = sorted(
            df[filter_column].dropna().astype(str).unique().tolist()
        )
        selected_values = st.multiselect(
            "Choose values to keep", category_values, default=category_values
        )
        filtered_df = df[df[filter_column].astype(str).isin(selected_values)]
        st.write(f"Records after filter: **{len(filtered_df)}**")
        st.dataframe(filtered_df, use_container_width=True)
        st.download_button(
            "⬇️ Download filtered records",
            filtered_df.to_csv(index=False).encode("utf-8"),
            "filtered_mental_health_data.csv",
            "text/csv",
        )
    else:
        st.info("No category/text columns are available for filtering.")
 
 

elif page == "🤖 ML Risk Assessment":
    st.title("🤖 Machine-Learning Demonstration")
    st.warning(
        "This is an educational model demonstration, not a diagnostic test or a "
        "substitute for a qualified mental-health professional."
    )

    # Evaluation results from the latest recorded train_model.py run.
    # Test split: 370 records; confusion matrix: [[141, 41], [51, 137]].
    st.subheader("📈 Understanding the model's accuracy")
    accuracy_col, correct_col, test_col = st.columns(3)
    accuracy_col.metric("Test accuracy", "75.14%")
    correct_col.metric("Correct predictions", "278 / 370")
    test_col.metric("Test records", "370")

    st.write(
        "Accuracy tells us what proportion of the unseen test records the model "
        "classified correctly. In the recorded evaluation, it correctly classified "
        "278 out of 370 records."
    )
    st.latex(r"\text{Accuracy} = \frac{\text{Correct predictions}}{\text{Total test predictions}} \times 100")
    st.info(
        "Calculation: (141 correct No predictions + 137 correct Yes predictions) "
        "/ 370 test records × 100 = 75.14%. The remaining 92 records were classified incorrectly."
    )

    st.markdown("**Confusion matrix from the model evaluation**")
    confusion_df = pd.DataFrame(
        [[141, 41], [51, 137]],
        index=["Actual No (0)", "Actual Yes (1)"],
        columns=["Predicted No (0)", "Predicted Yes (1)"],
    )
    st.dataframe(confusion_df, use_container_width=True)
    st.caption(
        "The diagonal values (141 and 137) are correct predictions. The other "
        "values (41 and 51) are incorrect predictions. Yes = 1 and No = 0, "
        "according to the dataset's Mental_Health_Condition target."
    )

    with st.expander("What do precision and recall mean?"):
        st.markdown(
            "- **Precision (No: 73%, Yes: 77%):** Of the records predicted as a "
            "class, how many actually belonged to that class in the test set.\n"
            "- **Recall (No: 77%, Yes: 73%):** Of the records that actually belonged "
            "to a class, how many the model correctly found.\n"
            "- **F1-score (about 75% for each class):** A combined measure of precision and recall."
        )

    st.caption(
        "These are the results from the recorded 80/20 train-test evaluation of "
        "the model (370 test records). They are not recalculated from the current "
        "slider values or from a newly uploaded dataset. Accuracy is a dataset "
        "performance measure, not a measure of diagnostic reliability."
    )
    st.divider()
    st.write("Enter the four lifestyle values used to train the Random Forest model.")

    def dataset_range(column, fallback_min, fallback_max, fallback_value):
        """Use the observed dataset range so app inputs match training data units."""
        if column not in df.columns:
            return float(fallback_min), float(fallback_max), float(fallback_value)
        values = pd.to_numeric(df[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if values.empty:
            return float(fallback_min), float(fallback_max), float(fallback_value)
        low, high = float(values.min()), float(values.max())
        if low == high:
            low -= 0.5
            high += 0.5
        default = float(values.median())
        return low, high, min(max(default, low), high)

    sleep_min, sleep_max, sleep_default = dataset_range("Sleep_Hours", 2, 12, 7)
    work_min, work_max, work_default = dataset_range("Work_Hours", 0, 80, 40)
    activity_min, activity_max, activity_default = dataset_range(
        "Physical_Activity_Hours", 0, 20, 5
    )

    col1, col2 = st.columns(2)
    with col1:
        sleep_hours = st.slider(
            "Sleep hours", min_value=sleep_min, max_value=sleep_max,
            value=sleep_default, step=0.5, key="ml_sleep_hours"
        )
        stress_level = st.select_slider(
            "Stress level", options=["Low", "Medium", "High"], value="Medium",
            key="ml_stress_level"
        )
    with col2:
        work_hours = st.slider(
            "Work hours (dataset units)", min_value=work_min, max_value=work_max,
            value=work_default, step=0.5, key="ml_work_hours"
        )
        activity_hours = st.slider(
            "Physical activity hours (dataset units)",
            min_value=activity_min, max_value=activity_max,
            value=activity_default, step=0.5, key="ml_activity_hours"
        )

    st.caption(
        "Work and physical-activity values use the ranges recorded in the dataset. "
        "Confirm the dataset's time units before interpreting these values."
    )

    if st.button("Run ML Prediction", use_container_width=True):
        if model is None or scaler is None:
            st.error("The trained model could not be loaded.")
            if model_load_error:
                st.code(model_load_error)
            st.info(
                "Check that models/model.pkl, models/scaler.pkl and "
                "models/encoders.pkl exist, then restart Streamlit."
            )
        else:
            try:
                # Keep exactly the training order:
                # Sleep_Hours, Stress_Level encoded 1/2/3, Work_Hours,
                # Physical_Activity_Hours.
                # The saved Random Forest was fitted with the column name
                # Stress_Level (numeric values 1, 2, 3), not Stress_Numeric.
                # Keep these names and their order identical to training.
                model_features = [
                    "Sleep_Hours",
                    "Stress_Level",
                    "Work_Hours",
                    "Physical_Activity_Hours",
                ]
                input_values = pd.DataFrame([{
                    "Sleep_Hours": float(sleep_hours),
                    "Stress_Level": float(STRESS_MAP[stress_level]),
                    "Work_Hours": float(work_hours),
                    "Physical_Activity_Hours": float(activity_hours),
                }], columns=model_features)

                # scaler.pkl is the fitted imputer from the training script.
                # Passing a DataFrame preserves feature names for scikit-learn.
                processed_values = scaler.transform(input_values)
                prediction = int(model.predict(processed_values)[0])
                predicted_label = "Yes" if prediction == 1 else "No"

                st.subheader("Model prediction")
                if prediction == 1:
                    st.warning(
                        "The model classified this input as **Yes** for the dataset's "
                        "Mental_Health_Condition target."
                    )
                else:
                    st.success(
                        "The model classified this input as **No** for the dataset's "
                        "Mental_Health_Condition target."
                    )
                st.caption(
                    "This is a statistical classification of four input values. It does not "
                    "establish whether a person has a mental-health disorder and should not "
                    "be used to make health decisions."
                )

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(processed_values)[0]
                    class_labels = [
                        "Yes" if int(label) == 1 else "No"
                        for label in model.classes_
                    ]
                    probability_df = pd.DataFrame({
                        "Class": class_labels,
                        "Model probability": probabilities,
                    })
                    st.plotly_chart(
                        px.bar(
                            probability_df,
                            x="Class",
                            y="Model probability",
                            title="Model class probabilities",
                            range_y=[0, 1],
                        ),
                        use_container_width=True,
                    )

                if hasattr(model, "feature_importances_"):
                    importance_df = pd.DataFrame({
                        "Feature": [
                            "Sleep hours", "Stress level", "Work hours",
                            "Physical activity hours"
                        ],
                        "Importance": model.feature_importances_,
                    })
                    st.plotly_chart(
                        px.bar(
                            importance_df,
                            x="Feature",
                            y="Importance",
                            title="Random Forest feature importance",
                        ),
                        use_container_width=True,
                    )

            except Exception as error:
                st.error(f"The trained model could not make a prediction: {error}")

    st.divider()
    st.subheader("📊 Compare your inputs with the dataset")
    comparison_items = [
        ("Sleep_Hours", "Sleep", sleep_hours, " h"),
        ("Work_Hours", "Work", work_hours, ""),
        ("Physical_Activity_Hours", "Physical activity", activity_hours, ""),
        ("Stress_Numeric" if "Stress_Numeric" in df.columns else "Stress_Level", "Stress (1 = Low, 3 = High)", STRESS_MAP[stress_level], ""),
    ]
    comparison_columns = st.columns(4)
    for slot, (column, label, user_value, unit) in zip(comparison_columns, comparison_items):
        if column in df.columns:
            values = pd.to_numeric(df[column], errors="coerce").dropna()
            if not values.empty:
                slot.metric(
                    label,
                    f"{user_value:g}{unit}",
                    delta=f"{user_value - values.mean():+.1f} vs dataset average",
                    delta_color="off",
                )

elif page == "🌱 Future Scope & Solutions":
    st.title("🌱 Future Scope & Solutions")
    st.write(
        "Mental-health problems are common, treatable and nothing to be ashamed of. "
        "This page explains how people are facing this problem today, where the field is "
        "heading, and what practical steps can help individuals, families, institutions "
        "and the country."
    )
 
    tab_now, tab_future, tab_solutions, tab_plan = st.tabs(
        [
            "😟 How people face it today",
            "🔮 Future scope",
            "✅ Solutions",
            "🧘 My daily action plan"
        ]
    )
 
   
    with tab_now:
        st.subheader("The situation in India today")
 
        k1, k2, k3 = st.columns(3)
        k1.metric("People affected", "≈ 1 in 7", help="Approximate share of Indians living with a mental-health condition (ICMR / Lancet Psychiatry, 2017).")
        k2.metric("Treatment gap", "70% – 90%", help="Share of people with a disorder who receive no treatment, depending on the condition (National Mental Health Survey 2015-16).")
        k3.metric("Psychiatrists", "< 1 per 100,000", help="Far below the WHO-suggested minimum of about 3 per 100,000 (approximate, published estimates).")
        st.caption(
            "Figures are approximate and come from published studies (ICMR/Lancet Psychiatry 2017, "
            "NIMHANS National Mental Health Survey 2015-16). Check the latest reports before quoting them."
        )
 
        st.markdown("### 📊 What the dataset shows")
        ds1, ds2 = st.columns(2)
        with ds1:
            if "Type of Mental Disorder" in df.columns and "New Cases / 100,000" in df.columns:
                fs_rate_df = (
                    df.assign(_rate=pd.to_numeric(df["New Cases / 100,000"], errors="coerce"))
                    .dropna(subset=["Type of Mental Disorder", "_rate"])
                    .groupby("Type of Mental Disorder")["_rate"]
                    .mean()
                    .round(1)
                    .reset_index()
                    .sort_values("_rate", ascending=False)
                )
                fs_rate_df.columns = ["Disorder", "Average new cases per 100,000"]
                if not fs_rate_df.empty:
                    st.plotly_chart(
                        px.bar(
                            fs_rate_df,
                            x="Disorder",
                            y="Average new cases per 100,000",
                            color_discrete_sequence=["#2A9D8F"],
                            title="Average new cases per 100,000 by disorder",
                        ),
                        use_container_width=True,
                    )
                else:
                    st.info("No usable values for new cases per 100,000.")
            else:
                st.info("This chart needs 'Type of Mental Disorder' and 'New Cases / 100,000' columns.")
        with ds2:
            if "Occupation" in df.columns and "Stress_Level" in df.columns:
                fs_stress_df = df.dropna(subset=["Occupation", "Stress_Level"]).copy()
                fs_stress_df["_high"] = (
                    fs_stress_df["Stress_Level"].astype(str).str.strip().str.lower() == "high"
                )
                fs_stress_df = (
                    fs_stress_df.groupby("Occupation")["_high"]
                    .mean()
                    .mul(100)
                    .round(1)
                    .reset_index()
                    .sort_values("_high", ascending=False)
                )
                fs_stress_df.columns = ["Occupation", "High-stress share (%)"]
                if not fs_stress_df.empty:
                    st.plotly_chart(
                        px.bar(
                            fs_stress_df,
                            x="Occupation",
                            y="High-stress share (%)",
                            color_discrete_sequence=["#264653"],
                            title="Share of high-stress records by occupation",
                        ),
                        use_container_width=True,
                    )
                else:
                    st.info("No usable stress values.")
            else:
                st.info("This chart needs 'Occupation' and 'Stress_Level' columns.")
        st.caption(
            "These charts use the records in the loaded dataset, not the whole population of India. "
            "They show patterns in this file and are not diagnoses."
        )

        st.markdown("### Common challenges people face")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                "- **Stigma and fear of judgement:** many people hide symptoms or call them "
                "'weakness', so help is delayed.\n"
                "- **Low awareness:** stress, anxiety and depression are often mistaken for "
                "laziness, bad attitude or 'just a phase'.\n"
                "- **Shortage of professionals:** very few psychiatrists and psychologists, "
                "mostly in big cities.\n"
                "- **Urban–rural gap:** villages and small towns have limited services and "
                "long travel distances.\n"
                "- **Cost of care:** private therapy can be expensive and insurance cover has "
                "historically been limited."
            )
        with c2:
            st.markdown(
                "- **Academic and career pressure:** exams, competition, job insecurity and "
                "long working hours.\n"
                "- **Sleep loss and screen overload:** late-night scrolling, social-media "
                "comparison and cyber-bullying.\n"
                "- **Loneliness:** nuclear families, migration for jobs and study, and "
                "less community contact.\n"
                "- **Financial and family stress:** debt, unemployment, relationship conflict.\n"
                "- **Substance use:** alcohol, tobacco and drugs used to cope, which worsen "
                "the problem."
            )
 
        st.markdown("### Who is especially at risk?")
        r1, r2, r3 = st.columns(3)
        r1.info("**Students & young adults**\n\nExam pressure, career uncertainty, social media, peer pressure.")
        r2.info("**Working professionals**\n\nLong hours, burnout, job insecurity, poor work-life balance.")
        r3.info("**Other vulnerable groups**\n\nElderly people, new mothers, farmers, migrant workers, people with chronic illness.")
 
        st.markdown("### Warning signs to notice")
        st.markdown(
            "- Feeling sad, empty, anxious or irritable for **more than two weeks**\n"
            "- Big changes in sleep or appetite\n"
            "- Losing interest in things you used to enjoy\n"
            "- Difficulty concentrating, falling grades or work performance\n"
            "- Pulling away from friends and family\n"
            "- Using alcohol or other substances to cope\n"
            "- Thoughts of hopelessness or of harming yourself"
        )
        st.warning(
            "These signs do not prove a disorder, but they are a good reason to talk to someone. "
            "If you have thoughts of harming yourself, please contact Tele-MANAS on **14416** or "
            "emergency services right away."
        )
 
 
    with tab_future:
        st.subheader("Where mental-health care in India is heading")
        st.write(
            "The need is large, but there are strong opportunities to close the gap in the "
            "coming years."
        )
 
        with st.expander("📞 Tele-mental-health and digital access", expanded=True):
            st.markdown(
                "- Services like **Tele-MANAS** (14416) can reach people in remote areas, in "
                "many languages, at any hour.\n"
                "- Video and chat counselling reduces travel cost and the fear of being seen "
                "at a clinic.\n"
                "- Future growth: more languages, better follow-up, and links to local hospitals."
            )
        with st.expander("🤖 AI and data-driven screening (with human oversight)"):
            st.markdown(
                "- Early-screening tools and chatbots can help people recognise problems sooner "
                "and point them to professionals.\n"
                "- Data analysis, like this project, can show which groups and regions need "
                "the most support.\n"
                "- Important: AI should **support** doctors and counsellors, not replace them. "
                "Models need validated data, privacy protection and checks for bias."
            )
        with st.expander("⌚ Wearables and lifestyle monitoring"):
            st.markdown(
                "- Phones and smartwatches can track sleep, activity and routine changes that "
                "may signal rising stress.\n"
                "- Gentle reminders and nudges can encourage healthy habits.\n"
                "- Needs strong consent and privacy safeguards."
            )
        with st.expander("🏫 Schools, colleges and workplaces"):
            st.markdown(
                "- Trained counsellors and peer-support groups in every institution.\n"
                "- Mental-health literacy included in the curriculum.\n"
                "- Employee-assistance programmes, flexible work and burnout prevention."
            )
        with st.expander("🏥 Integration into primary healthcare"):
            st.markdown(
                "- Training community health workers, ASHA workers and general doctors to "
                "identify and manage common conditions.\n"
                "- Building on the **National Mental Health Programme**, the **District Mental "
                "Health Programme** and the **Mental Healthcare Act, 2017**."
            )
        with st.expander("⚖️ Policy, insurance and research"):
            st.markdown(
                "- Wider insurance coverage for mental-health treatment.\n"
                "- More funding for research on Indian populations and local languages.\n"
                "- Public campaigns to reduce stigma."
            )
 
        st.markdown("### Future scope of this project")
        st.markdown(
            "- Train the model on larger, validated, representative Indian datasets.\n"
            "- Add more inputs such as age, occupation, screen time and social support.\n"
            "- Support regional languages (Hindi, Punjabi, Tamil and more).\n"
            "- Add an anonymous self-check questionnaire based on standard tools like PHQ-9 and "
            "GAD-7, shown only as screening, not diagnosis.\n"
            "- Add a verified directory of counsellors and clinics by city and state.\n"
            "- Deploy online so students, colleges and NGOs can use it."
        )

        st.markdown("### 🗂️ Project status")
        status_df = pd.DataFrame(
            [
                ("Dataset explorer and analytics dashboard", "Done"),
                ("Linear and polynomial regression", "Done"),
                ("Care Navigator (Jalandhar listings)", "Done"),
                ("Daily checklist and 7-day tracker", "Done"),
                ("Verified directory for more cities and states", "In progress"),
                ("Train on larger, validated Indian datasets", "Planned"),
                ("PHQ-9 / GAD-7 style anonymous self-check", "Planned"),
                ("Regional language support", "Planned"),
                ("Online deployment", "Planned"),
            ],
            columns=["Feature", "Status"],
        )
        st.dataframe(status_df, use_container_width=True, hide_index=True)
        status_counts = status_df["Status"].value_counts()
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Done", int(status_counts.get("Done", 0)))
        sc2.metric("In progress", int(status_counts.get("In progress", 0)))
        sc3.metric("Planned", int(status_counts.get("Planned", 0)))
        st.caption("Update this table in the code as the project moves forward.")
 
   
    with tab_solutions:
        st.subheader("Practical solutions to overcome the problem")
        st.write("Solutions work best when they are combined at every level.")
 
        s1, s2 = st.columns(2)
        with s1:
            with st.container(border=True):
                st.markdown("#### 🙋 For individuals")
                st.markdown(
                    "- Keep a regular sleep routine (about 7–9 hours for adults).\n"
                    "- Be physically active most days, even a 30-minute walk helps.\n"
                    "- Limit late-night screens and social-media comparison.\n"
                    "- Practise slow breathing, meditation or yoga.\n"
                    "- Break big tasks into small steps and take regular breaks.\n"
                    "- Avoid using alcohol or drugs to cope.\n"
                    "- **Talk to someone early** instead of waiting until things feel unbearable."
                )
            with st.container(border=True):
                st.markdown("#### 👨‍👩‍👧 For family and friends")
                st.markdown(
                    "- Listen without judging or rushing to give advice.\n"
                    "- Say: 'I'm here for you, how can I help?'\n"
                    "- Do not dismiss feelings with 'just be strong'.\n"
                    "- Encourage them to see a doctor or counsellor, and offer to go along.\n"
                    "- Keep checking in, recovery takes time."
                )
        with s2:
            with st.container(border=True):
                st.markdown("#### 🏫 For schools, colleges and workplaces")
                st.markdown(
                    "- Provide counsellors and a safe, confidential way to ask for help.\n"
                    "- Reduce unnecessary pressure: balanced workloads and realistic deadlines.\n"
                    "- Train teachers, managers and peers to spot warning signs.\n"
                    "- Create a culture where taking mental-health leave is accepted."
                )
            with st.container(border=True):
                st.markdown("#### 🏛️ For government and society")
                st.markdown(
                    "- Train more mental-health professionals and primary-care workers.\n"
                    "- Expand tele-services and district-level care.\n"
                    "- Improve insurance cover and affordability of treatment.\n"
                    "- Run awareness campaigns to end stigma.\n"
                    "- Protect patient rights and privacy (Mental Healthcare Act, 2017)."
                )
 
        st.markdown("### Professional treatment works")
        st.success(
            "Most common conditions such as anxiety and depression respond well to treatment, "
            "which may include talk therapy (for example CBT), medicines prescribed by a "
            "psychiatrist, lifestyle changes, and support groups. Recovery is possible."
        )
 
        st.markdown("### Where to get help")
        h1, h2, h3 = st.columns(3)
        h1.info("**Tele-MANAS**\n\n14416 (24/7, free, many languages)")
        h2.info("**Doctor / psychiatrist**\n\nVisit a district hospital, medical college or a trusted private clinic.")
        h3.info("**Trusted person**\n\nTell a friend, family member, teacher or colleague how you feel.")
        st.caption(
            "Helpline details can change; confirm on official government websites. "
            "See the Care Navigator and Crisis & Emergency Safety pages for more."
        )
 
   
    with tab_plan:
        st.subheader("🧘 My daily wellbeing checklist")
        st.write("Tick the healthy habits you completed today. This is a simple self-care tracker, not a test.")
 
        habits = [
            "😴 Slept 7–9 hours last night",
            "🚶 Moved my body for at least 30 minutes",
            "🥗 Ate regular, balanced meals and drank enough water",
            "📵 Took a break from screens / social media",
            "🫁 Did 5 minutes of breathing, meditation or prayer",
            "💬 Talked to a friend or family member",
            "🌞 Spent some time outdoors in daylight",
            "📝 Wrote down my thoughts or one thing I'm grateful for",
        ]
        done = 0
        for i, habit in enumerate(habits):
            if st.checkbox(habit, key=f"habit_{i}"):
                done += 1
 
        st.progress(done / len(habits))
        st.write(f"Habits completed today: **{done} / {len(habits)}**")
 
        if done == len(habits):
            st.success("Wonderful! You looked after yourself well today. 🌟")
        elif done >= 4:
            st.info("Good progress. Small steady habits make a big difference over time.")
        else:
            st.warning(
                "Try adding just one or two habits tomorrow. If you have been feeling low or "
                "anxious for more than two weeks, consider talking to a professional."
            )
 
        st.divider()
        st.subheader("Quick lifestyle check")
        q1, q2 = st.columns(2)
        my_sleep = q1.slider("My average sleep (hours)", 2.0, 12.0, 7.0, 0.5, key="plan_sleep")
        my_activity = q1.slider("My physical activity (hours/day)", 0.0, 5.0, 0.5, 0.5, key="plan_act")
        my_screen = q2.slider("My leisure screen time (hours/day)", 0.0, 12.0, 4.0, 0.5, key="plan_screen")
        my_social = q2.select_slider(
            "How often do I talk to people I trust?",
            options=["Rarely", "Sometimes", "Often", "Daily"],
            value="Sometimes",
            key="plan_social",
        )
 
        tips = []
        if my_sleep < 7:
            tips.append("😴 Try a fixed bedtime and keep your phone away 30–60 minutes before sleep.")
        if my_sleep > 9:
            tips.append("⏰ Very long sleep can also be tiring. Keep a regular wake-up time and get morning light.")
        if my_activity < 0.5:
            tips.append("🚶 Start with a 15–20 minute walk and slowly build up.")
        if my_screen > 4:
            tips.append("📵 Set app time limits and replace some screen time with a hobby or a walk.")
        if my_social in ("Rarely", "Sometimes"):
            tips.append("💬 Reach out to one person today, a short call or message is enough.")
        if not tips:
            tips.append("✅ Your routine looks balanced. Keep it up and keep checking in with yourself.")
 
        for tip in tips:
            st.write(tip)
        st.caption("These are general wellbeing suggestions, not medical advice or a diagnosis.")
 

        st.divider()
        st.subheader("📅 My 7-day tracker")
        st.write(
            "Save today's habit count to a day of the week and watch your week build up. "
            "This stays only in this browser session and nothing is stored."
        )
        week_days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        if "week_log" not in st.session_state:
            st.session_state["week_log"] = {day: None for day in week_days}

        w1, w2, w3 = st.columns([2, 1, 1])
        log_day = w1.selectbox("Save today's habits to", week_days, key="week_day")
        w2.write("")
        w3.write("")
        if w2.button("💾 Save", use_container_width=True, key="week_save"):
            st.session_state["week_log"][log_day] = done
        if w3.button("↺ Reset week", use_container_width=True, key="week_reset"):
            st.session_state["week_log"] = {day: None for day in week_days}

        week_df = pd.DataFrame(
            {
                "Day": week_days,
                "Habits completed": [st.session_state["week_log"][day] for day in week_days],
            }
        )
        logged_df = week_df.dropna(subset=["Habits completed"])

        if logged_df.empty:
            st.info("Nothing saved yet. Tick your habits above, pick a day and press Save.")
        else:
            m1, m2 = st.columns(2)
            m1.metric("Days saved", f"{len(logged_df)} / 7")
            m2.metric("Average habits per day", f"{logged_df['Habits completed'].mean():.1f} / {len(habits)}")
            week_fig = px.bar(
                week_df,
                x="Day",
                y="Habits completed",
                range_y=[0, len(habits)],
                text_auto=True,
                color_discrete_sequence=["#2A9D8F"],
                title="Habits completed each day this week",
            )
            week_fig.update_xaxes(categoryorder="array", categoryarray=week_days)
            st.plotly_chart(week_fig, use_container_width=True)
            st.download_button(
                "⬇️ Download my week as CSV",
                data=logged_df.to_csv(index=False).encode("utf-8"),
                file_name="my_week_habits.csv",
                mime="text/csv",
            )
        st.caption(
            "This is a simple self-care tracker, not a test or a diagnosis. Skipping a day is fine."
        )


elif page == "🏥 Care Navigator":
    st.title("🏥 Care Navigator")
    st.write(
        "Use trusted services and official resources to look for mental-health support."
    )
    st.info(
        "The links below are general resources, not a list of individually verified doctors. "
        "Check current availability and credentials before booking care."
    )
 
    resources = [
        {
            "name": "Dr. Ashmeet Singh (Psychiatrist), ANR Hospital",
            "detail": "MBBS, MD Psychiatry (Manipal University), MIPS. Practising since 2009. Jalandhar psychiatrist.",
            "contact": "309, New Jawahar Nagar, Near Guru Amar Dass Chowk, Model Town, Jalandhar, PB 144001. Mon-Sat 9:30am-6pm, closed Sunday. Fee: Rs. 600.",
            "url": "https://threebestrated.in/psychiatrists-in-jalandhar-pb",
        },
        {
            "name": "Dr. Rahul Saini (Psychiatrist), Goodwill Hospital",
            "detail": "MBBS, MD (Safdarjung Hospital, New Delhi). Registered with the Punjab Medical Council. Jalandhar psychiatrist.",
            "contact": "Hoshiarpur Road, Near Krishna Sweets, Rama Mandi, Jalandhar, PB 144023. Mon-Sat 5pm-7:30pm, closed Sunday.",
            "url": "https://threebestrated.in/psychiatrists-in-jalandhar-pb",
        },
        {
            "name": "Dr. Abhilakshya Jyoti (Psychiatrist), Unity Critical Care Hospital",
            "detail": "MBBS, MD. Jalandhar psychiatrist. The hospital lists 24/7 emergency care.",
            "contact": "Pratap Bagh Road, Partap Bagh, Chahar Bagh, Central Town, Jalandhar, PB 144004. Mon-Sat 11am-9pm, Sunday 1pm-3pm.",
            "url": "https://threebestrated.in/psychiatrists-in-jalandhar-pb",
        },
        {
            "name": "Dr. Sumeet Gupta (Psychiatrist), Ashoka Hospital",
            "detail": "MBBS, DPM, MIPS. Managing Director and Consultant Psychiatrist at Ashoka Hospital (NABH accredited, ECHS empanelled), a mental-health hospital in Jalandhar since 1979. Jalandhar psychiatrist.",
            "contact": "123, Shaheed Udham Singh Nagar, Opp. TV Centre, Behind K.L. Saigal Memorial Trust, Jalandhar, PB 144001. Appointments: 7400150016, 7087437556, 7087727444. Call to confirm OPD timings and fees.",
            "url": "https://ashokahospital.co.in/",
        },
    ]
 
    search_text = st.text_input("Search resource name or description")

    from urllib.parse import quote_plus

    online_query = search_text.strip() or "psychiatrist"
    if "jalandhar" not in online_query.lower():
        online_query += " in Jalandhar"
    st.link_button(
        "🔎 Search online",
        "https://www.google.com/maps/search/" + quote_plus(online_query),
    )

    for resource in resources:
        if search_text.lower() in (
            resource["name"] + " " + resource["detail"]
        ).lower():
            with st.container(border=True):
                st.subheader(resource["name"])
                st.write(resource["detail"])
                st.write(f"**Contact:** {resource['contact']}")
 
    st.divider()
    st.subheader("Preparing for an appointment")
    st.markdown(
        "- Write down what you have been experiencing and when it started.\n"
        "- Note any questions you want to ask.\n"
        "- Ask about the professional's qualifications, fees, privacy practices and available languages.\n"
        "- If you are in immediate danger, contact local emergency services or a trusted person now."
    )
 
 

elif page == "🛡️ Crisis & Emergency Safety":
    st.title("🛡️ Crisis Support and Grounding")
    st.error(
        "If you or someone else is in immediate danger, contact local emergency services "
        "or go to the nearest emergency department."
    )

    # ---------- Call buttons ----------
    st.markdown(
        """
        <div style="display:flex; gap:12px; flex-wrap:wrap; margin: 8px 0 12px 0;">
            <a href="tel:14416" style="flex:1; min-width:220px; text-align:center; padding:16px;
               border-radius:12px; background:#264653; color:#FFFFFF; font-size:20px;
               font-weight:bold; text-decoration:none;">
               📞 Call Tele-MANAS<br>14416 (24/7)
            </a>
            <a href="tel:112" style="flex:1; min-width:220px; text-align:center; padding:16px;
               border-radius:12px; background:#B5342C; color:#FFFFFF; font-size:20px;
               font-weight:bold; text-decoration:none;">
               🚨 Emergency<br>112
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "On a phone, these buttons open your dialler. On a computer, dial the number from your phone."
    )

    c1, c2 = st.columns(2)
    c1.info(
        "### Tele-MANAS\n**14416**\nIndia's 24/7 tele-mental-health support line"
    )
    c2.info(
        "### Trusted person\nContact a friend, family member, teacher, or another person "
        "you trust and tell them you need support."
    )
    st.caption(
        "Helpline details can change; if a number does not connect, use official government "
        "information or local emergency services."
    )
 
    st.divider()
    st.subheader("🫁 Guided 4–7–8 breathing steps")
    breathing_step = st.radio(
        "Choose a breathing phase",
        [
            "1. Inhale gently for 4 seconds",
            "2. Hold gently for 7 seconds",
            "3. Exhale slowly for 8 seconds",
        ],
    )
 
    if breathing_step.startswith("1"):
        st.info("Breathe in gently through your nose. Do not force a deep breath.")
    elif breathing_step.startswith("2"):
        st.warning("Hold only if comfortable. Skip breath-holding if it causes discomfort.")
    else:
        st.success("Breathe out slowly and comfortably. Repeat only if it feels helpful.")
 
    st.caption(
        "This grounding exercise is optional and is not a replacement for urgent or professional support."
    )

    # ---------- Guided breathing timer ----------
    st.divider()
    st.subheader("⏱️ Guided breathing timer")
    st.write(
        "Press Start and follow the words on the screen. The timer walks through "
        "inhale, hold and exhale for you."
    )
    t1, t2 = st.columns(2)
    breath_cycles = t1.slider("Number of rounds", 1, 4, 2, key="crisis_cycles")
    skip_hold = t2.checkbox(
        "Skip the breath-hold (recommended if holding feels uncomfortable)",
        key="crisis_skip_hold",
    )

    if st.button("▶️ Start guided breathing", use_container_width=True, key="crisis_breath_start"):
        import time

        phases = [("Breathe in gently through your nose", 4)]
        if not skip_hold:
            phases.append(("Hold gently, only if comfortable", 7))
        phases.append(("Breathe out slowly through your mouth", 8))

        breath_box = st.empty()
        for round_number in range(1, breath_cycles + 1):
            for phase_text, seconds in phases:
                for remaining in range(seconds, 0, -1):
                    breath_box.info(
                        f"**Round {round_number} of {breath_cycles}**\n\n"
                        f"### {phase_text}\n\n## {remaining}"
                    )
                    time.sleep(1)
        breath_box.success(
            "Well done. Notice how your body feels now. Repeat only if it helps, "
            "and reach out to someone you trust if you still feel unsafe."
        )
    st.caption(
        "Stop at any time by refreshing the page. If breathing exercises make you dizzy "
        "or more anxious, stop and breathe normally."
    )

    # ---------- 5-4-3-2-1 grounding ----------
    st.divider()
    st.subheader("🌿 5-4-3-2-1 grounding")
    st.write(
        "This brings your attention back to the present moment. Take your time and tick each "
        "step when you are done."
    )
    grounding_steps = [
        "👀 Name **5 things** you can see",
        "✋ Notice **4 things** you can feel (your feet on the floor, your clothes, the chair)",
        "👂 Listen for **3 things** you can hear",
        "👃 Find **2 things** you can smell, or two scents you like",
        "👅 Name **1 thing** you can taste, or one slow sip of water",
    ]
    grounding_done = 0
    for g_index, g_step in enumerate(grounding_steps):
        if st.checkbox(g_step, key=f"ground_{g_index}"):
            grounding_done += 1
    st.progress(grounding_done / len(grounding_steps))
    if grounding_done == len(grounding_steps):
        st.success(
            "Well done. Take one more slow breath. If you still feel overwhelmed, "
            "please call Tele-MANAS on 14416 or talk to someone you trust."
        )
    st.caption("This is optional and is not a replacement for urgent or professional support.")

    # ---------- Personal safety plan ----------
    st.divider()
    st.subheader("📝 My personal safety plan")
    st.write(
        "Writing a plan when you feel steadier can help you act sooner when things get hard. "
        "Fill in what fits you. Nothing here is saved by this app, so download it to keep it."
    )
    sp1, sp2 = st.columns(2)
    with sp1:
        plan_signs = st.text_area(
            "My warning signs (thoughts, feelings or situations that tell me I am struggling)",
            key="plan_signs",
            height=110,
        )
        plan_calming = st.text_area(
            "Things that help me feel calmer (music, a walk, prayer, a hobby)",
            key="plan_calming",
            height=110,
        )
        plan_places = st.text_area(
            "Safe places or people I can be around",
            key="plan_places",
            height=110,
        )
    with sp2:
        plan_people = st.text_area(
            "People I can call or message (name and number)",
            key="plan_people",
            height=110,
        )
        plan_pro = st.text_area(
            "My doctor, counsellor or clinic (name and number)",
            key="plan_pro",
            height=110,
        )
        plan_reason = st.text_area(
            "One reason that matters to me",
            key="plan_reason",
            height=110,
        )

    plan_text = (
        "MY PERSONAL SAFETY PLAN\n"
        "=======================\n\n"
        f"My warning signs:\n{plan_signs.strip() or '-'}\n\n"
        f"Things that help me feel calmer:\n{plan_calming.strip() or '-'}\n\n"
        f"Safe places or people:\n{plan_places.strip() or '-'}\n\n"
        f"People I can call or message:\n{plan_people.strip() or '-'}\n\n"
        f"My doctor, counsellor or clinic:\n{plan_pro.strip() or '-'}\n\n"
        f"One reason that matters to me:\n{plan_reason.strip() or '-'}\n\n"
        "Emergency numbers:\n"
        "Tele-MANAS: 14416 (24/7)\n"
        "Emergency services: 112\n"
    )
    st.download_button(
        "⬇️ Download my safety plan",
        data=plan_text.encode("utf-8"),
        file_name="my_safety_plan.txt",
        mime="text/plain",
    )
    st.caption(
        "This plan is a personal tool, not a diagnosis or treatment. Share it with someone "
        "you trust. If you are in immediate danger, call 112 or go to the nearest emergency department."
    )



elif page == "ℹ️ About & Resources":
    st.title("ℹ️ About Mental Health Disorders in India")
    st.subheader("Project objectives")
    st.markdown(
        "- Explore mental-health-related datasets.\n"
        "- Summarize data using tables, charts and descriptive statistics.\n"
        "- Demonstrate how a saved classification model can be used.\n"
        "- Explain how people face mental-health problems today, the future scope, and practical solutions.\n"
        "- Provide general links to mental-health information and support."
    )
 
    st.subheader("Important limitations")
    st.markdown(
        "- Dataset results depend on the quality and representativeness of the uploaded data.\n"
        "- Generated demo data is fictional and must not be used as evidence about India.\n"
        "- A model prediction is not a diagnosis, medical advice, or a validated personal risk assessment.\n"
        "- Statistics on the Future Scope & Solutions page are approximate; verify them against the latest official reports.\n"
        "- Resource links are provided for general information; confirm current services directly."
    )
 
    st.subheader("Helpful resources")
    st.markdown(
        "- [Ministry of Health and Family Welfare](https://mohfw.gov.in/)\n"
        "- [NIMHANS](https://nimhans.ac.in/)\n"
        "- [WHO — Mental Health](https://www.who.int/health-topics/mental-health)\n"
        "- [Tele-MANAS information](https://mohfw.gov.in/)"
    )
    st.success("For support in India, Tele-MANAS can be reached at **14416**.")
 
    st.subheader("Expected project folder structure")
    st.code(
        "Mentalindia/\n"
        "├── app.py\n"
        "├── FINAL_DATA.csv\n"
        "└── models/\n"
        "    ├── model.pkl\n"
        "    ├── scaler.pkl\n"
        "    └── encoders.pkl",
        language="text",
    )