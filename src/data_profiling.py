
import pandas as pd
import numpy as np


def detect_column_type(series, column_name):
    """Identify the likely type of a dataset column."""

    name = str(column_name).lower()

    if pd.api.types.is_bool_dtype(series):
        return "Boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "Date/Time"

    if pd.api.types.is_numeric_dtype(series):
        return "Numerical"

    # Detect date-like text columns
    date_keywords = [
        "date", "time", "year", "month",
        "timestamp", "dob"
    ]

    if any(keyword in name for keyword in date_keywords):

        converted = pd.to_datetime(
            series.dropna(),
            errors="coerce"
        )

        if len(converted) > 0:
            if converted.notna().mean() >= 0.8:
                return "Date/Time"

    # Detect other date-like string columns
    if series.dtype == "object" or pd.api.types.is_string_dtype(series):

        values = series.dropna()

        if len(values) > 0:
            sample = values.astype(str).head(100)

            date_pattern = sample.str.contains(
                r"[-/]\d{1,2}[-/]|T\d{2}:",
                regex=True
            ).mean()

            if date_pattern >= 0.8:
                converted = pd.to_datetime(
                    values,
                    errors="coerce"
                )

                if converted.notna().mean() >= 0.8:
                    return "Date/Time"

    unique_count = series.nunique()
    total_count = series.notna().sum()

    if total_count == 0:
        return "Empty"

    unique_ratio = unique_count / total_count

    if unique_ratio <= 0.05 or unique_count <= 20:
        return "Categorical"

    return "Text"


def detect_outliers(series):
    """Detect potential numerical outliers using IQR."""

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if len(values) < 4:
        return 0

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    if iqr == 0:
        return 0

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    outliers = (
        (values < lower_limit) |
        (values > upper_limit)
    )

    return int(outliers.sum())


def profile_dataset(df):
    """Generate a complete automatic dataset profile."""

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    column_details = []

    numerical_columns = []
    categorical_columns = []
    date_columns = []
    text_columns = []
    boolean_columns = []

    outlier_details = []

    for column in df.columns:

        series = df[column]

        detected_type = detect_column_type(
            series,
            column
        )

        missing_count = int(series.isna().sum())

        missing_percentage = round(
            (missing_count / len(df)) * 100,
            2
        )

        unique_count = int(series.nunique())

        column_details.append({
            "Column": str(column),
            "Data Type": detected_type,
            "Missing Values": missing_count,
            "Missing %": missing_percentage,
            "Unique Values": unique_count
        })

        if detected_type == "Numerical":

            numerical_columns.append(column)

            outlier_count = detect_outliers(series)

            outlier_details.append({
                "Column": str(column),
                "Potential Outliers": outlier_count
            })

        elif detected_type == "Categorical":
            categorical_columns.append(column)

        elif detected_type == "Date/Time":
            date_columns.append(column)

        elif detected_type == "Text":
            text_columns.append(column)

        elif detected_type == "Boolean":
            boolean_columns.append(column)

    column_info = pd.DataFrame(column_details)

    numeric_summary = df[numerical_columns].describe().T

    outlier_summary = pd.DataFrame(outlier_details)

    profile = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing": int(df.isna().sum().sum()),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "date_columns": date_columns,
        "text_columns": text_columns,
        "boolean_columns": boolean_columns,
        "column_info": column_info,
        "numeric_summary": numeric_summary,
        "outlier_summary": outlier_summary
    }

    return profile
