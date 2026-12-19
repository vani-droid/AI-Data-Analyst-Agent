
import pandas as pd
from io import BytesIO
from pathlib import Path


def get_excel_sheets(file_bytes):
    """
    Return all worksheet names from an Excel file.
    """
    try:
        excel_file = pd.ExcelFile(BytesIO(file_bytes))
        return excel_file.sheet_names

    except Exception as e:
        raise ValueError(f"Unable to read Excel sheets: {e}")


def load_dataset(file_bytes, filename, sheet_name=None):
    """
    Load CSV or Excel data and return a Pandas DataFrame.
    """

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    if not filename:
        raise ValueError("Filename is missing.")

    extension = Path(filename).suffix.lower()

    try:
        if extension == ".csv":

            # Try common CSV encodings
            encodings = ["utf-8", "utf-8-sig", "latin1"]

            df = None

            for encoding in encodings:
                try:
                    df = pd.read_csv(
                        BytesIO(file_bytes),
                        encoding=encoding
                    )
                    break
                except UnicodeDecodeError:
                    continue

            if df is None:
                raise ValueError("Unable to decode CSV file.")

        elif extension in [".xlsx", ".xls"]:

            excel_file = pd.ExcelFile(BytesIO(file_bytes))

            if sheet_name is None:
                sheet_name = excel_file.sheet_names[0]

            if sheet_name not in excel_file.sheet_names:
                raise ValueError(
                    f"Worksheet '{sheet_name}' was not found. "
                    f"Available sheets: {excel_file.sheet_names}"
                )

            df = pd.read_excel(
                excel_file,
                sheet_name=sheet_name
            )

        else:
            raise ValueError(
                "Unsupported file format. Upload CSV, XLSX, or XLS."
            )

        # Validate the loaded dataset
        if df is None:
            raise ValueError("Dataset loading returned None.")

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Loaded data is not a Pandas DataFrame.")

        if df.empty:
            raise ValueError("The uploaded dataset has no rows.")

        # Clean column names
        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        return df

    except Exception as e:
        raise ValueError(f"Dataset loading failed: {e}")
