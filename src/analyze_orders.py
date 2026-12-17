import os
import sys
from pathlib import Path
#analyse de commandes avec Spark SQL et fenêtres glissantes (5 orders en 10 min)
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "processed"
input_path = data_dir / "orders.csv"

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("AnalyzeOrders")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    orders = (
        spark.read
        .option("header", True)
        .csv(str(input_path))
        .withColumn(
            "order_datetime",
            F.to_timestamp("order_datetime", "yyyy-MM-dd HH:mm:ss"),
        )
        .withColumn("amount", F.col("amount").cast("decimal(18,2)"))
        .withColumn("total_quantity", F.col("total_quantity").cast("long"))
        .cache()
    )

    # Analyse des clients avec Spark SQL.
    orders.createOrReplaceTempView("orders")

    customers = spark.sql("""
        SELECT
            customer_id,
            COUNT(*) AS order_count,
            ROUND(SUM(amount), 2) AS total_spent,
            ROUND(AVG(amount), 2) AS average_order_amount,
            MAX(amount) AS largest_order,
            MIN(order_datetime) AS first_order,
            MAX(order_datetime) AS last_order
        FROM orders
        GROUP BY customer_id
    """)

    print("Clients avec les montants d'achat les plus élevés :")

    customers.orderBy(
        F.desc("total_spent"), "customer_id"
    ).show(10, truncate=False)

    customers.orderBy("customer_id").toPandas().to_csv(
        data_dir / "customer_summary.csv",
        index=False,
        encoding="utf-8",
    )

    # Comptage des commandes sur les 10 dernières minutes.
    timed_orders = orders.withColumn(
        "order_seconds",
        F.col("order_datetime").cast("long"),
    )

    window_10min = (
        Window
        .partitionBy("customer_id")
        .orderBy("order_seconds")
        .rangeBetween(-600, 0)
    )

    scored_orders = timed_orders.withColumn(
        "orders_last_10min",
        F.count("*").over(window_10min),
    )

    alerts = (
        scored_orders
        .filter(F.col("orders_last_10min") > 5)
        .withColumn(
            "alert_reason",
            F.lit("Plus de 5 commandes sur les 10 dernières minutes"),
        )
        .drop("order_seconds")
        .cache()
    )

    print("Nombre de commandes signalées :", alerts.count())

    alerts.orderBy(
        "order_datetime", "customer_id", "order_id"
    ).show(20, truncate=False)

    alerts.orderBy(
        "order_datetime", "customer_id", "order_id"
    ).toPandas().to_csv(
        data_dir / "alerts_frequency.csv",
        index=False,
        encoding="utf-8",
    )

    # Vérification : afficher les commandes de chaque fenêtre d'alerte.
    source_orders = timed_orders.alias("o")

    triggered = alerts.select(
        "order_id",
        "customer_id",
        "order_datetime",
    ).alias("a")

    details = (
        source_orders.join(
            triggered,
            (F.col("o.customer_id") == F.col("a.customer_id"))
            & (
                F.col("o.order_seconds")
                >= F.col("a.order_datetime").cast("long") - 600
            )
            & (
                F.col("o.order_seconds")
                <= F.col("a.order_datetime").cast("long")
            ),
            "inner",
        )
        .select(
            F.col("a.order_id").alias("trigger_order"),
            F.col("o.customer_id").alias("customer_id"),
            F.col("o.order_id").alias("included_order"),
            F.col("o.order_datetime").alias("order_datetime"),
            F.col("o.amount").alias("amount"),
        )
    )

    print("Commandes comprises dans chaque fenêtre d'alerte :")

    details.orderBy(
        "trigger_order", "order_datetime", "included_order"
    ).show(50, truncate=False)

    details.orderBy(
        "trigger_order", "order_datetime", "included_order"
    ).toPandas().to_csv(
        data_dir / "alerts_frequency_details.csv",
        index=False,
        encoding="utf-8",
    )

    print("Fichiers créés :")
    print("- customer_summary.csv")
    print("- alerts_frequency.csv")
    print("- alerts_frequency_details.csv")

finally:
    spark.stop()