import os
import sys
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

project_dir = Path(__file__).resolve().parent.parent
excel_path = project_dir / "data" / "raw" / "Online Retail.xlsx"
csv_path = project_dir / "data" / "processed" / "online_retail.csv"

if not excel_path.exists():
    raise FileNotFoundError(
        "Placez Online Retail.xlsx dans le dossier data/raw."
    )

csv_path.parent.mkdir(parents=True, exist_ok=True)

if not csv_path.exists():
    print("Conversion du fichier Excel en CSV...")

    data = pd.read_excel(
        excel_path,
        engine="openpyxl",
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
            "CustomerID": "string",
        },
    )

    data.to_csv(csv_path, index=False, encoding="utf-8")
    print("Conversion terminée.")

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("LoadOnlineRetail")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", False)
        .option("multiLine", True)
        .option("quote", '"')
        .option("escape", '"')
        .csv(str(csv_path))
    )

    print("Nombre de lignes :", df.count())
    print("Colonnes :", df.columns)

    df.show(5, truncate=False)
    df.printSchema()

finally:
    spark.stop()