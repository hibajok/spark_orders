import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "processed"

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("MergeAlerts")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    frequency = (
        spark.read
        .option("header", True)
        .csv(str(data_dir / "alerts_frequency.csv"))
        .select(
            "order_id",
            "customer_id",
            F.col("orders_last_10min").cast("int").alias(
                "orders_last_10min"
            ),
        )
        .withColumn("frequency_alert", F.lit(True))
    )

    amount = (
        spark.read
        .option("header", True)
        .csv(str(data_dir / "alerts_amount.csv"))
        .select(
            "order_id",
            "customer_id",
            F.col("previous_order_count").cast("long").alias(
                "previous_order_count"
            ),
            F.col("previous_average").cast("decimal(18,2)").alias(
                "previous_average"
            ),
            F.col("amount_ratio").cast("double").alias("amount_ratio"),
        )
        .withColumn("amount_alert", F.lit(True))
    )

    # Chaque fichier doit contenir une ligne par commande.
    for name, df in [("frequency", frequency), ("amount", amount)]:
        duplicates = (
            df.groupBy("order_id", "customer_id")
            .count()
            .filter(F.col("count") > 1)
        )

        if duplicates.limit(1).count() > 0:
            raise ValueError(f"Commandes répétées dans le fichier {name}.")

    combined = (
        frequency.join(
            amount,
            ["order_id", "customer_id"],
            "full_outer",
        )
        .fillna({
            "frequency_alert": False,
            "amount_alert": False,
        })
    )

    orders = (
        spark.read
        .option("header", True)
        .csv(str(data_dir / "orders.csv"))
        .select(
            "order_id",
            "customer_id",
            F.to_timestamp(
                "order_datetime", "yyyy-MM-dd HH:mm:ss"
            ).alias("order_datetime"),
            F.col("amount").cast("decimal(18,2)").alias("amount"),
        )
    )

    final_alerts = (
        combined.join(
            orders,
            ["order_id", "customer_id"],
            "left",
        )
        .withColumn(
            "rule_count",
            F.col("frequency_alert").cast("int")
            + F.col("amount_alert").cast("int"),
        )
        .withColumn(
            "alert_reasons",
            F.concat_ws(
                " | ",
                F.when(
                    F.col("frequency_alert"),
                    F.lit("Plus de 5 commandes en 10 minutes"),
                ),
                F.when(
                    F.col("amount_alert"),
                    F.lit("Montant supérieur à 3 fois la moyenne précédente"),
                ),
            ),
        )
        .select(
            "order_id",
            "customer_id",
            "order_datetime",
            "amount",
            "frequency_alert",
            "amount_alert",
            "rule_count",
            "orders_last_10min",
            "previous_order_count",
            "previous_average",
            "amount_ratio",
            "alert_reasons",
        )
        .cache()
    )

    overlap = final_alerts.filter(
        F.col("frequency_alert") & F.col("amount_alert")
    ).count()

    unique_count = final_alerts.count()

    assert unique_count == frequency.count() + amount.count() - overlap

    print("Commandes signalées par les deux règles :", overlap)
    print("Nombre de commandes distinctes signalées :", unique_count)

    final_alerts.orderBy(
        F.desc("rule_count"), "order_datetime", "order_id"
    ).show(20, truncate=False)

    final_alerts.orderBy(
        "order_datetime", "order_id"
    ).toPandas().to_csv(
        data_dir / "alerts_all.csv",
        index=False,
        encoding="utf-8",
    )

    print("Fichier alerts_all.csv créé dans data/processed.")

finally:
    spark.stop()