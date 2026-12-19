
import pandas as pd
import plotly.express as px
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
CHART_DIR = BASE_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)


def create_visualizations(df):

    if df is None or df.empty:
        return []

    data = df.copy()
    charts = []

    # Detect column types
    numeric_cols = data.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_cols = data.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    # Detect date columns
    date_cols = []

    for col in data.columns:

        if col in numeric_cols:
            continue

        converted = pd.to_datetime(
            data[col], errors="coerce"
        )

        if len(data) > 0 and converted.notna().mean() >= 0.7:
            data[col] = converted
            date_cols.append(col)

    # Remove likely ID columns from chart candidates
    def is_id_column(col):
        name = str(col).lower().replace(" ", "_")
        return (
            name == "id"
            or name.endswith("_id")
            or name.startswith("id_")
        )

    numeric_cols = [
        col for col in numeric_cols
        if not is_id_column(col)
    ]

    categorical_cols = [
        col for col in categorical_cols
        if not is_id_column(col)
    ]

    # --------------------------------
    # 1. CATEGORICAL BAR CHARTS
    # --------------------------------

    for category in categorical_cols[:4]:

        counts = (
            data[category]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(10)
            .reset_index()
        )

        if not counts.empty:

            counts.columns = [category, "Count"]

            fig = px.bar(
                counts,
                x=category,
                y="Count",
                title=f"Distribution of {category}",
                color="Count",
                text="Count"
            )

            fig.update_layout(
                xaxis_title=category,
                yaxis_title="Count",
                template="plotly_white"
            )

            charts.append(
                (f"{category} Distribution", fig)
            )

    # --------------------------------
    # 2. NUMERICAL HISTOGRAMS
    # --------------------------------

    for col in numeric_cols[:4]:

        values = data[col].dropna()

        if len(values) > 0:

            fig = px.histogram(
                data,
                x=col,
                title=f"Distribution of {col}",
                nbins=30,
                marginal="box"
            )

            fig.update_layout(
                template="plotly_white"
            )

            charts.append(
                (f"{col} Distribution", fig)
            )

    # --------------------------------
    # 3. CATEGORY-WISE NUMERIC ANALYSIS
    # --------------------------------

    if categorical_cols and numeric_cols:

        category = categorical_cols[0]

        for metric in numeric_cols[:3]:

            grouped = (
                data.groupby(category, dropna=False)[metric]
                .mean()
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )

            grouped[category] = (
                grouped[category]
                .fillna("Missing")
                .astype(str)
            )

            fig = px.bar(
                grouped,
                x=category,
                y=metric,
                title=f"Average {metric} by {category}",
                color=metric
            )

            fig.update_layout(
                template="plotly_white"
            )

            charts.append(
                (f"{metric} by {category}", fig)
            )

    # --------------------------------
    # 4. CORRELATION HEATMAP
    # --------------------------------

    if len(numeric_cols) >= 2:

        correlation = data[numeric_cols].corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            title="Numerical Correlation Heatmap",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1
        )

        fig.update_layout(
            template="plotly_white"
        )

        charts.append(
            ("Correlation Heatmap", fig)
        )

    # --------------------------------
    # 5. SCATTER PLOT
    # --------------------------------

    if len(numeric_cols) >= 2:

        fig = px.scatter(
            data,
            x=numeric_cols[0],
            y=numeric_cols[1],
            title=(
                f"{numeric_cols[0]} vs "
                f"{numeric_cols[1]}"
            ),
            trendline="ols" if len(data) >= 3 else None
        )

        fig.update_layout(
            template="plotly_white"
        )

        charts.append(
            ("Relationship Analysis", fig)
        )

    # --------------------------------
    # 6. DATE-BASED LINE CHARTS
    # --------------------------------

    if date_cols and numeric_cols:

        date_col = date_cols[0]
        metric = numeric_cols[0]

        date_data = data[
            [date_col, metric]
        ].dropna().copy()

        if not date_data.empty:

            date_data["Period"] = (
                date_data[date_col]
                .dt.to_period("M")
                .dt.to_timestamp()
            )

            trend = (
                date_data.groupby("Period")[metric]
                .sum()
                .reset_index()
            )

            fig = px.line(
                trend,
                x="Period",
                y=metric,
                markers=True,
                title=f"{metric} Trend Over Time"
            )

            fig.update_layout(
                template="plotly_white"
            )

            charts.append(
                ("Time Trend Analysis", fig)
            )

    return charts
