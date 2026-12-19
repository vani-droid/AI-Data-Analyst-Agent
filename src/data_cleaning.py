
import pandas as pd


def clean_data(df):

    # Create a copy to protect original data
    df = df.copy()

    print("\n===== DATA QUALITY REPORT =====")

    # 1. Check dataset shape
    print("Original rows:", len(df))

    # 2. Check missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # 3. Check duplicate records
    duplicates = df.duplicated().sum()
    print("\nDuplicate Records:", duplicates)

    # Remove duplicates
    df = df.drop_duplicates()

    # 4. Convert date column
    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"],
        errors="coerce"
    )

    # 5. Convert numerical columns
    numeric_columns = ["Quantity", "Unit_Price"]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # 6. Remove rows with missing critical values
    required_columns = [
        "Order_ID",
        "Order_Date",
        "Product",
        "Region",
        "Quantity",
        "Unit_Price"
    ]

    df = df.dropna(subset=required_columns)

    print("\nCleaned rows:", len(df))
    print("Removed rows:", len(pd.read_csv(
        "data/sales_data.csv"
    )) - len(df))

    print("\nData Cleaning Completed!")

    return df
