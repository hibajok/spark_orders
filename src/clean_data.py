import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

project_dir = Path(__file__).resolve().parent.parent
input_path = project_dir / "data" / "processed" / "online_retail.csv"
output_path = project_dir / "data" / "processed" / "orders.csv"

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("CleanOnlineRetail")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    df = (
        spark.read
        .option("header", True)
        .option("multiLine", True)
        .option("quote", '"')
        .option("escape", '"')
        .csv(str(input_path))
    )

    df = (
        df
        .withColumn("InvoiceNo", F.trim(F.col("InvoiceNo")))
        .withColumn("CustomerID", F.trim(F.col("CustomerID")))
        .withColumn("Quantity", F.col("Quantity").cast("int"))
        .withColumn("UnitPrice", F.col("UnitPrice").cast("decimal(18,4)"))
        .withColumn(
            "InvoiceDate",
            F.to_timestamp("InvoiceDate", "yyyy-MM-dd HH:mm:ss"),
        )
    )

    total_rows = df.count()

    # On conserve uniquement les lignes de ventes exploitables.
    valid = (
        F.col("InvoiceNo").isNotNull()
        & (F.col("InvoiceNo") != "")
        & ~F.upper(F.col("InvoiceNo")).startswith("C")
        & F.col("CustomerID").isNotNull()
        & (F.col("CustomerID") != "")
        & F.col("InvoiceDate").isNotNull()
        & (F.col("Quantity") > 0)
        & (F.col("UnitPrice") > 0)
    )

    clean_df = (
        df.filter(valid)
        .withColumn(
            "line_amount",
            F.col("Quantity") * F.col("UnitPrice"),
        )
        .cache()
    )

    clean_rows = clean_df.count()

    print("Lignes originales :", total_rows)
    print("Lignes conservées :", clean_rows)
    print("Lignes exclues :", total_rows - clean_rows)

    orders = (
        clean_df
        .groupBy("InvoiceNo", "CustomerID")
        .agg(
            F.min("InvoiceDate").alias("order_datetime"),
            F.round(F.sum("line_amount"), 2).alias("amount"),
            F.sum("Quantity").alias("total_quantity"),
            F.countDistinct("StockCode").alias("distinct_products"),
            F.count("*").alias("line_count"),
        )
        .withColumnRenamed("InvoiceNo", "order_id")
        .withColumnRenamed("CustomerID", "customer_id")
        .cache()
    )

    print("Nombre de commandes :", orders.count())
    print(
        "Nombre de clients :",
        orders.select("customer_id").distinct().count(),
    )

    orders.orderBy("order_datetime", "order_id").show(10, truncate=False)

    # Export local adapté à cette petite table agrégée.
    orders.orderBy("order_datetime", "order_id").toPandas().to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    print("Fichier orders.csv créé dans data/processed.")

finally:
    spark.stop()