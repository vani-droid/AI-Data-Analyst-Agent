
import pandas as pd


def analyze_dataset(df):

    analysis = {}

    # 1. Automatic Dataset Summary
    analysis["summary_text"] = (
        f"Dataset contains {df.shape[0]} rows and "
        f"{df.shape[1]} columns."
    )

    # 2. Numerical Analysis
    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:
        analysis["numeric_summary"] = numeric_df.describe().T
    else:
        analysis["numeric_summary"] = pd.DataFrame()

    # 3. Categorical Analysis
    categorical_summary = {}

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string"]
    )

    for column in categorical_columns.columns:

        categorical_summary[column] = {
            "unique_values": df[column].nunique(),
            "most_frequent": (
                df[column].mode().iloc[0]
                if not df[column].mode().empty else "N/A"
            ),
            "frequency": (
                df[column].value_counts().iloc[0]
                if not df[column].value_counts().empty else 0
            )
        }

    analysis["categorical_summary"] = categorical_summary

    # 4. Correlation Analysis
    if len(numeric_df.columns) >= 2:
        analysis["correlation"] = numeric_df.corr()
    else:
        analysis["correlation"] = pd.DataFrame()

    # 5. Date Analysis
    date_columns = df.select_dtypes(
        include=["datetime", "datetimetz"]
    ).columns

    date_summary = {}

    for column in date_columns:
        date_summary[column] = {
            "earliest": str(df[column].min()),
            "latest": str(df[column].max())
        }

    analysis["date_summary"] = date_summary

    return analysis
