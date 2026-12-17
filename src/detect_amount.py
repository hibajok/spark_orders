import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "processed"

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("DetectUnusualAmounts")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    orders = (
        spark.read
        .option("header", True)
        .csv(str(data_dir / "orders.csv"))
        .withColumn(
            "order_datetime",
            F.to_timestamp("order_datetime", "yyyy-MM-dd HH:mm:ss"),
        )
        .withColumn("amount", F.col("amount").cast("decimal(18,2)"))
        .withColumn(
            "order_seconds",
            F.col("order_datetime").cast("long"),
        )
    )

    # Uniquement les commandes à un instant strictement antérieur.
    history_window = (
        Window
        .partitionBy("customer_id")
        .orderBy("order_seconds")
        .rangeBetween(Window.unboundedPreceding, -1)
    )

    scored = (
        orders
        .withColumn(
            "previous_order_count",
            F.count("*").over(history_window),
        )
        .withColumn(
            "previous_average",
            F.avg("amount").over(history_window),
        )
    )

    alerts = (
        scored
        .filter(
            (F.col("previous_order_count") >= 5)
            & (F.col("amount") > 3 * F.col("previous_average"))
        )
        .withColumn(
            "amount_ratio",
            F.round(F.col("amount") / F.col("previous_average"), 2),
        )
        .withColumn(
            "previous_average",
            F.round(F.col("previous_average"), 2),
        )
        .withColumn(
            "alert_reason",
            F.lit("Montant supérieur à 3 fois la moyenne précédente"),
        )
        .select(
            "order_id",
            "customer_id",
            "order_datetime",
            "amount",
            "previous_order_count",
            "previous_average",
            "amount_ratio",
            "alert_reason",
        )
        .cache()
    )

    print("Commandes avec un montant inhabituel :", alerts.count())

    alerts.orderBy(
        F.desc("amount_ratio"), "order_id"
    ).show(20, truncate=False)

    alerts.orderBy(
        "order_datetime", "order_id"
    ).toPandas().to_csv(
        data_dir / "alerts_amount.csv",
        index=False,
        encoding="utf-8",
    )

    print("Fichier alerts_amount.csv créé dans data/processed.")

finally:
    spark.stop()