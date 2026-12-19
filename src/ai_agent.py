
import os
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


# ==========================================
# 1. GROQ API CONNECTION
# ==========================================

def get_groq_client():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "Groq API key is missing. Check your .env file."
        )

    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )


# ==========================================
# 2. DATASET UNDERSTANDING
# ==========================================

def generate_business_summary(df):

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    df = df.copy()

    summary = []

    # Basic dataset information
    summary.append("DATASET OVERVIEW")
    summary.append(f"Total Rows: {len(df)}")
    summary.append(f"Total Columns: {len(df.columns)}")
    summary.append(f"Column Names: {list(df.columns)}")

    summary.append(
        f"Missing Values: {df.isnull().sum().sum()}"
    )

    summary.append(
        f"Duplicate Rows: {df.duplicated().sum()}"
    )

    # Numerical analysis
    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:

        summary.append("\nNUMERICAL ANALYSIS")

        summary.append(
            numeric_df.describe().round(2).to_string()
        )

    # Categorical analysis
    categorical_df = df.select_dtypes(
        include=["object", "category", "string"]
    )

    if not categorical_df.empty:

        summary.append("\nCATEGORICAL ANALYSIS")

        for column in categorical_df.columns:

            summary.append(f"\nColumn: {column}")

            summary.append(
                f"Unique Values: {df[column].nunique()}"
            )

            summary.append(
                "Most Frequent Values:\n"
                + df[column].value_counts().head(5).to_string()
            )

    # Date analysis
    summary.append("\nDATE ANALYSIS")

    for column in df.columns:

        if not pd.api.types.is_numeric_dtype(df[column]):

            dates = pd.to_datetime(
                df[column],
                errors="coerce"
            )

            valid_dates = dates.dropna()

            if (
                len(valid_dates) > 0
                and len(valid_dates) >= len(df) * 0.5
            ):

                summary.append(
                    f"{column}: "
                    f"{valid_dates.min()} to {valid_dates.max()}"
                )

    # Sales-specific analysis when applicable
    if (
        "Quantity" in df.columns
        and "Unit_Price" in df.columns
    ):

        quantity = pd.to_numeric(
            df["Quantity"], errors="coerce"
        )

        price = pd.to_numeric(
            df["Unit_Price"], errors="coerce"
        )

        revenue = quantity * price

        summary.append("\nSALES BUSINESS METRICS")

        summary.append(
            f"Total Revenue: Rs. {revenue.sum():,.2f}"
        )

        summary.append(
            f"Total Quantity Sold: {quantity.sum():,.0f}"
        )

        if "Order_ID" in df.columns:

            summary.append(
                f"Total Orders: {df['Order_ID'].nunique()}"
            )

        if "Product" in df.columns:

            product_sales = pd.DataFrame({
                "Product": df["Product"],
                "Revenue": revenue,
                "Quantity": quantity
            })

            summary.append("\nTOP PRODUCTS BY REVENUE")

            summary.append(
                product_sales.groupby("Product")["Revenue"]
                .sum()
                .nlargest(10)
                .to_string()
            )

        if "Category" in df.columns:

            category_sales = pd.DataFrame({
                "Category": df["Category"],
                "Revenue": revenue
            })

            summary.append("\nREVENUE BY CATEGORY")

            summary.append(
                category_sales.groupby("Category")["Revenue"]
                .sum()
                .sort_values(ascending=False)
                .to_string()
            )

        if "Region" in df.columns:

            region_sales = pd.DataFrame({
                "Region": df["Region"],
                "Revenue": revenue
            })

            summary.append("\nREVENUE BY REGION")

            summary.append(
                region_sales.groupby("Region")["Revenue"]
                .sum()
                .sort_values(ascending=False)
                .to_string()
            )

    return "\n".join(summary)


# ==========================================
# 3. AI RESPONSE GENERATION
# ==========================================

def generate_ai_answer(df, question):

    try:

        client = get_groq_client()

        dataset_summary = generate_business_summary(df)

        prompt = f"""
You are an expert AI Business Data Analyst.

Analyze the following dataset information.

DATASET INFORMATION:
{dataset_summary}

USER QUESTION:
{question}

INSTRUCTIONS:

1. Answer the user's exact question.
2. Use only the supplied dataset information.
3. Never invent statistics, numbers or facts.
4. Explain important patterns clearly.
5. Identify business opportunities when supported by data.
6. Give practical recommendations when relevant.
7. Use Indian Rupees (Rs.) for revenue metrics when applicable.
8. If information is unavailable, clearly mention it.
9. Distinguish correlation from causation.
10. Format answers using headings and bullet points.
11. Do not assume every dataset contains sales information.
12. Explain your reasoning using available evidence.

Provide a clear and professional response.
"""

        response = client.chat.completions.create(

            model="openai/gpt-oss-20b",

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional AI Data Analyst "
                        "specializing in data analysis, business "
                        "intelligence and actionable insights."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.3,
            max_tokens=1500
        )

        return response.choices[0].message.content

    except Exception as e:

        return f"AI analysis error: {str(e)}"


# ==========================================
# 4. AUTOMATIC AI BUSINESS INSIGHTS
# ==========================================

def generate_ai_insights(df):

    question = """
Analyze this dataset and generate a comprehensive report.

Include:

1. Overall dataset understanding.
2. Important numerical patterns.
3. Important categorical patterns.
4. Top-performing segments where identifiable.
5. Potential business opportunities.
6. Data quality observations.
7. Five practical recommendations.

Only provide conclusions supported by the dataset.
Mention limitations wherever necessary.
"""

    return generate_ai_answer(df, question)


# ==========================================
# 5. BUSINESS QUESTION ANSWERING
# ==========================================

def answer_business_question(df, question):

    if df is None or df.empty:
        return "Please upload a valid dataset."

    if not question or not question.strip():
        return "Please enter a question."

    question = question.lower().strip()

    df = df.copy()

    # Prepare numerical sales columns
    if (
        "Quantity" in df.columns
        and "Unit_Price" in df.columns
    ):

        quantity = pd.to_numeric(
            df["Quantity"], errors="coerce"
        )

        price = pd.to_numeric(
            df["Unit_Price"], errors="coerce"
        )

        valid = quantity.notna() & price.notna()

        # Total Revenue
        if "total revenue" in question:

            revenue = (quantity[valid] * price[valid]).sum()

            return f"Total Revenue: Rs. {revenue:,.2f}"

        # Total Quantity
        if "total quantity" in question:

            total_quantity = quantity.sum()

            return (
                f"Total Quantity Sold: "
                f"{total_quantity:,.0f}"
            )

        # Total Orders
        if "total orders" in question:

            if "Order_ID" not in df.columns:
                return "Order_ID column is unavailable."

            orders = df["Order_ID"].nunique()

            return f"Total Orders: {orders:,}"

        # Best-selling Product
        if "best selling product" in question:

            if "Product" not in df.columns:
                return "Product column is unavailable."

            product_data = pd.DataFrame({
                "Product": df["Product"],
                "Quantity": quantity
            })

            product = (
                product_data.groupby("Product")["Quantity"]
                .sum()
                .idxmax()
            )

            return (
                f"Best-selling Product by Quantity: {product}"
            )

        # Highest Revenue Region
        if "highest revenue region" in question:

            if "Region" not in df.columns:
                return "Region column is unavailable."

            region_data = pd.DataFrame({
                "Region": df["Region"],
                "Revenue": quantity * price
            })

            region = (
                region_data.groupby("Region")["Revenue"]
                .sum()
                .idxmax()
            )

            return (
                f"Highest Revenue Region: {region}"
            )

    # Use Groq AI for general questions
    return generate_ai_answer(df, question)
