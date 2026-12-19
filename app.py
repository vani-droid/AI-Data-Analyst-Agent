
import streamlit as st
import pandas as pd
import sys
import hashlib
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS AND IMPORTS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

# Add src folder before importing project modules
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Project imports
from data_loader import load_dataset, get_excel_sheets
from data_analysis import analyze_dataset
from data_profiling import profile_dataset
from ai_agent import generate_ai_insights, answer_business_question

# Import visualization after configuring the path
from visualization import create_visualizations


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Data Analyst Agent",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# 3. MODERN UI THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #F7F7FC;
    color: #202044;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1 {
    color: #21145B !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #30216D !important;
    font-weight: 700 !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #211B5B, #4230A0);
}

[data-testid="stSidebar"] * {
    color: white;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E8E2FF;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 3px 12px rgba(62, 42, 130, 0.06);
}

[data-testid="stMetricLabel"] {
    color: #68618A !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #30216D !important;
    font-weight: 800;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #6038E8, #8055F5);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #4425B8;
    border: none;
    transform: translateY(-2px);
}

[data-testid="stDataFrame"] {
    border: 1px solid #E8E2FF;
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stExpander"] {
    background: white;
    border: 1px solid #E8E2FF;
    border-radius: 12px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

[data-testid="stPlotlyChart"] {
    background: white;
    padding: 12px;
    border: 1px solid #E8E2FF;
    border-radius: 16px;
    box-shadow: 0 3px 12px rgba(62, 42, 130, 0.05);
}

hr {
    border-color: #E8E2FF;
    margin-top: 25px;
    margin-bottom: 25px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. APPLICATION HEADER
# ==========================================

st.title("🤖 AI Data Analyst Agent")

st.caption(
    "Upload any dataset, understand your data, "
    "analyze patterns and get intelligent insights."
)


# ==========================================
# 5. SESSION STATE INITIALIZATION
# ==========================================

DEFAULT_SESSION_VALUES = {
    "active_df": None,
    "dataset_name": None,
    "dataset_id": None,
    "chat_history": [],
    "ai_insights": None
}

for key, value in DEFAULT_SESSION_VALUES.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# 6. SIDEBAR - DATASET UPLOAD
# ==========================================

st.sidebar.header("📂 Dataset Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload your dataset",
    type=["csv", "xlsx", "xls"],
    help="Supported formats: CSV, XLSX and XLS"
)


# ==========================================
# 7. DATASET LOADING
# ==========================================

if uploaded_file is not None:

    try:

        file_bytes = uploaded_file.getvalue()

        if not file_bytes:
            raise ValueError("The uploaded file is empty.")

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        sheet_name = None

        # Excel worksheet selection
        if uploaded_file.name.lower().endswith(
            (".xlsx", ".xls")
        ):

            sheets = get_excel_sheets(file_bytes)

            if not sheets:
                raise ValueError(
                    "No worksheets found in the Excel file."
                )

            sheet_name = st.selectbox(
                "Select Excel Worksheet",
                sheets,
                key=f"excel_sheet_{file_hash}"
            )

        # Unique dataset identifier
        dataset_key = f"{file_hash}_{sheet_name}"

        # Reload when dataset changes or DataFrame is missing
        if (
            st.session_state.active_df is None
            or st.session_state.dataset_id != dataset_key
        ):

            with st.spinner("Loading dataset..."):

                df = load_dataset(
                    file_bytes,
                    uploaded_file.name,
                    sheet_name
                )

            # Validate returned DataFrame
            if df is None:
                raise ValueError(
                    "load_dataset() returned None. "
                    "Check data_loader.py."
                )

            if not isinstance(df, pd.DataFrame):
                raise TypeError(
                    "Expected a Pandas DataFrame."
                )

            if df.empty:
                raise ValueError(
                    "The uploaded dataset contains no rows."
                )

            # Save dataset
            st.session_state.active_df = df.copy(deep=True)

            st.session_state.dataset_name = uploaded_file.name

            st.session_state.dataset_id = dataset_key

            # Reset previous dataset information
            st.session_state.chat_history = []

            st.session_state.ai_insights = None

            st.success(
                "Dataset loaded successfully!"
            )

    except Exception as e:

        st.error(
            f"Dataset loading failed: {e}"
        )

        st.stop()


# ==========================================
# 8. GET ACTIVE DATASET
# ==========================================

df = st.session_state.active_df

if df is None:

    st.info(
        "👈 Please upload a CSV or Excel dataset to continue."
    )

    st.stop()

if not isinstance(df, pd.DataFrame):

    st.error(
        "Invalid dataset. Please upload again."
    )

    st.stop()

if df.empty:

    st.warning(
        "The uploaded dataset is empty."
    )

    st.stop()


# ==========================================
# 9. UPLOADED DATASET INFORMATION
# ==========================================

st.divider()

st.subheader("📁 Uploaded Dataset")

col1, col2 = st.columns(2)

with col1:

    st.write(
        f"**Dataset Name:** {st.session_state.dataset_name}"
    )

with col2:

    st.write(
        f"**Dataset Dimensions:** "
        f"{df.shape[0]:,} rows × {df.shape[1]:,} columns"
    )


# ==========================================
# 10. AUTOMATIC DATA PROFILING
# ==========================================

st.divider()

st.subheader("🧠 AI Dataset Understanding")

profile = None

try:

    with st.spinner("Understanding your dataset..."):

        profile = profile_dataset(df)

    if not isinstance(profile, dict):
        raise ValueError(
            "profile_dataset() must return a dictionary."
        )

    required_keys = [
        "total_rows",
        "total_columns",
        "total_missing",
        "duplicate_rows",
        "numerical_columns",
        "categorical_columns",
        "date_columns",
        "text_columns",
        "boolean_columns",
        "column_info",
        "numeric_summary",
        "outlier_summary"
    ]

    missing_keys = [
        key for key in required_keys
        if key not in profile
    ]

    if missing_keys:
        raise KeyError(
            f"Missing profiling keys: {missing_keys}"
        )

    # Dataset Overview
    st.markdown("### 📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Rows",
        f"{profile['total_rows']:,}"
    )

    col2.metric(
        "Total Columns",
        f"{profile['total_columns']:,}"
    )

    col3.metric(
        "Missing Values",
        f"{profile['total_missing']:,}"
    )

    col4.metric(
        "Duplicate Rows",
        f"{profile['duplicate_rows']:,}"
    )

    # Column Classification
    st.divider()

    st.markdown("### 🔍 Column Type Detection")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Numerical",
        len(profile["numerical_columns"])
    )

    col2.metric(
        "Categorical",
        len(profile["categorical_columns"])
    )

    col3.metric(
        "Date / Time",
        len(profile["date_columns"])
    )

    col4.metric(
        "Text",
        len(profile["text_columns"])
    )

    col5.metric(
        "Boolean",
        len(profile["boolean_columns"])
    )

    # Column Information
    st.divider()

    st.markdown("### 📋 Column Information")

    st.dataframe(
        profile["column_info"],
        use_container_width=True,
        hide_index=True
    )

    # Numerical Statistics
    st.divider()

    st.markdown("### 🔢 Numerical Statistics")

    if (
        isinstance(profile["numeric_summary"], pd.DataFrame)
        and not profile["numeric_summary"].empty
    ):

        st.dataframe(
            profile["numeric_summary"],
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns detected."
        )

    # Outlier Detection
    st.divider()

    st.markdown("### 📉 Potential Outlier Detection")

    if (
        isinstance(profile["outlier_summary"], pd.DataFrame)
        and not profile["outlier_summary"].empty
    ):

        st.dataframe(
            profile["outlier_summary"],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Outliers are identified using the IQR method. "
            "They are not automatically removed."
        )

    else:

        st.info(
            "No numerical columns available for outlier detection."
        )

    # Dataset Characteristics
    st.divider()

    with st.expander("📂 View Dataset Characteristics"):

        st.write(
            "**Numerical Columns:**",
            profile["numerical_columns"]
        )

        st.write(
            "**Categorical Columns:**",
            profile["categorical_columns"]
        )

        st.write(
            "**Date / Time Columns:**",
            profile["date_columns"]
        )

        st.write(
            "**Text Columns:**",
            profile["text_columns"]
        )

        st.write(
            "**Boolean Columns:**",
            profile["boolean_columns"]
        )

except Exception as e:

    st.error(
        f"Data profiling failed: {e}"
    )


# ==========================================
# 11. DATASET PREVIEW
# ==========================================

st.divider()

st.subheader("👀 Dataset Preview")

st.dataframe(
    df.head(100),
    use_container_width=True,
    hide_index=True
)

st.caption(
    f"Showing first {min(100, len(df)):,} rows "
    f"out of {len(df):,} total rows."
)


# ==========================================
# 12. INTELLIGENT DATA ANALYSIS
# ==========================================

st.divider()

st.header("🧠 Intelligent Data Analysis")

try:

    with st.spinner("Analyzing your dataset..."):

        analysis = analyze_dataset(df)

    if not isinstance(analysis, dict):
        raise ValueError(
            "analyze_dataset() must return a dictionary."
        )

    # Automatic Summary
    st.subheader("📊 Automatic Dataset Summary")

    st.info(
        analysis.get(
            "summary_text",
            "No automatic summary available."
        )
    )

    # Numerical Analysis
    st.subheader("🔢 Numerical Analysis")

    numeric_summary = analysis.get("numeric_summary")

    if (
        isinstance(numeric_summary, pd.DataFrame)
        and not numeric_summary.empty
    ):

        st.dataframe(
            numeric_summary,
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns detected."
        )

    # Categorical Analysis
    st.subheader("📋 Categorical Analysis")

    categorical_summary = analysis.get(
        "categorical_summary", {}
    )

    if categorical_summary:

        for column, details in categorical_summary.items():

            with st.expander(f"Analysis: {column}"):

                st.write(
                    f"Unique Values: {details.get('unique_values', 'N/A')}"
                )

                st.write(
                    f"Most Frequent Value: {details.get('most_frequent', 'N/A')}"
                )

                st.write(
                    f"Frequency: {details.get('frequency', 'N/A')}"
                )

    else:

        st.info(
            "No categorical columns detected."
        )

    # Correlation Analysis
    st.subheader("🔗 Correlation Analysis")

    correlation = analysis.get("correlation")

    if (
        isinstance(correlation, pd.DataFrame)
        and not correlation.empty
    ):

        st.dataframe(
            correlation,
            use_container_width=True
        )

    else:

        st.info(
            "At least two numerical columns are required."
        )

    # Date Analysis
    st.subheader("📅 Date Analysis")

    date_summary = analysis.get("date_summary", {})

    if date_summary:

        for column, details in date_summary.items():

            with st.expander(f"Date Column: {column}"):

                st.write(
                    f"Earliest Date: {details.get('earliest', 'N/A')}"
                )

                st.write(
                    f"Latest Date: {details.get('latest', 'N/A')}"
                )

                st.write(
                    f"Valid Dates: {details.get('valid_dates', 'N/A')}"
                )

    else:

        st.info(
            "No date columns detected."
        )

except Exception as e:

    st.error(
        f"Intelligent analysis failed: {e}"
    )

# ========================================
# 12.5 AI-POWERED DATA VISUALIZATION
# ==========================================

st.divider()

st.header("📊 AI-Powered Data Visualization")

st.write(
    "Automatically generate interactive charts "
    "to understand your dataset and discover patterns."
)

try:

    with st.spinner("Generating interactive charts..."):

        # Generate charts using visualization.py
        charts = create_visualizations(df)

    if charts:

        st.success(
            f"Successfully generated {len(charts)} visualizations!"
        )

        # Display charts in two-column layout
        for i in range(0, len(charts), 2):

            col1, col2 = st.columns(2)

            # First chart
            title1, fig1 = charts[i]

            with col1:

                st.subheader(f"📈 {title1}")

                st.plotly_chart(
                    fig1,
                    use_container_width=True,
                    key=f"chart_{i}"
                )

            # Second chart, if available
            if i + 1 < len(charts):

                title2, fig2 = charts[i + 1]

                with col2:

                    st.subheader(f"📊 {title2}")

                    st.plotly_chart(
                        fig2,
                        use_container_width=True,
                        key=f"chart_{i+1}"
                    )

    else:

        st.info(
            "No suitable visualizations could be generated "
            "for this dataset."
        )

except Exception as e:

    st.error(
        f"Visualization generation failed: {e}"
    )



# ==========================================
# 13. AI-POWERED BUSINESS INSIGHTS
# ==========================================

st.divider()

st.header("🤖 AI-Powered Business Insights")

st.write(
    "Generate an intelligent business report using "
    "your uploaded dataset and Groq AI."
)

if st.button(
    "✨ Generate AI Business Insights",
    key="generate_insights",
    type="primary"
):

    try:

        with st.spinner(
            "Groq AI is analyzing your business data..."
        ):

            insights = generate_ai_insights(df)

        if not isinstance(insights, str) or not insights.strip():

            raise ValueError(
                "AI returned an empty or invalid response."
            )

        st.session_state.ai_insights = insights

    except Exception as e:

        st.error(
            f"AI insights generation failed: {e}"
        )

if st.session_state.ai_insights:

    st.subheader("📊 AI Business Analysis")

    st.markdown(
        st.session_state.ai_insights
    )

    st.download_button(
        label="📥 Download AI Insights",
        data=st.session_state.ai_insights,
        file_name="AI_Business_Insights.txt",
        mime="text/plain"
    )


# ==========================================
# 14. AI BUSINESS QUESTION ANSWERING
# ==========================================

st.divider()

st.header("💬 AI Business Analyst Chatbot")

st.write(
    "Ask questions about your uploaded dataset "
    "and receive answers powered by Groq AI."
)

# Display Chat History
for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Question Form
with st.form("business_question_form"):

    user_question = st.text_input(
        "Ask your business question",
        placeholder=(
            "Example: What are the important patterns "
            "in this dataset?"
        )
    )

    submitted = st.form_submit_button(
        "🚀 Ask AI"
    )

    if submitted:

        if not user_question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            st.session_state.chat_history.append({
                "role": "user",
                "content": user_question
            })

            try:

                with st.spinner(
                    "Groq AI is analyzing your question..."
                ):

                    answer = answer_business_question(
                        df,
                        user_question
                    )

                if not isinstance(answer, str) or not answer.strip():

                    raise ValueError(
                        "AI returned an empty or invalid answer."
                    )

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"AI error: {e}"
                })

            st.rerun()


# ==========================================
# 15. CLEAR CHAT HISTORY
# ==========================================

if st.session_state.chat_history:

    if st.button(
        "🗑️ Clear Chat History"
    ):

        st.session_state.chat_history = []

        st.rerun()


# ==========================================
# 16. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI Data Analyst Agent | "
    "Python • Pandas • NumPy • Streamlit • Groq API"
)