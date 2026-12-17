import os
import sys
from datetime import datetime, timedelta

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("TestAlertRules")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


def make_orders(customer, seconds, amounts):
    start = datetime(2024, 1, 1, 10, 0)

    return [
        (
            f"{customer}_{i + 1}",
            customer,
            start + timedelta(seconds=second),
            float(amount),
        )
        for i, (second, amount) in enumerate(zip(seconds, amounts))
    ]


try:
    # Tests de fréquence : clients indépendants.
    frequency_rows = (
        make_orders("five", [0, 60, 120, 180, 240], [100] * 5)
        + make_orders("six", [0, 60, 120, 180, 240, 300], [100] * 6)
        + make_orders("outside", [0, 60, 120, 180, 240, 601], [100] * 6)
        + make_orders("boundary", [0, 60, 120, 180, 240, 600], [100] * 6)
    )

    frequency_df = spark.createDataFrame(
        frequency_rows,
        ["order_id", "customer_id", "order_datetime", "amount"],
    ).withColumn("seconds", F.col("order_datetime").cast("long"))

    frequency_window = (
        Window.partitionBy("customer_id")
        .orderBy("seconds")
        .rangeBetween(-600, 0)
    )

    frequency_results = (
        frequency_df
        .withColumn("order_count", F.count("*").over(frequency_window))
        .filter(F.col("order_count") > 5)
    )

    actual_frequency = {
        row.order_id
        for row in frequency_results.select("order_id").collect()
    }

    expected_frequency = {"six_6", "boundary_6"}

    assert actual_frequency == expected_frequency, (
        f"Fréquence : attendu {expected_frequency}, "
        f"obtenu {actual_frequency}"
    )

    print("OK : 5 commandes ne déclenchent pas d'alerte.")
    print("OK : 6 commandes en 10 minutes déclenchent une alerte.")
    print("OK : limite de 600 secondes incluse, 601 secondes exclues.")

    # Tests de montant : historique à des instants distincts.
    amount_rows = (
        make_orders("high", [0, 60, 120, 180, 240, 300], [100] * 5 + [400])
        + make_orders("equal", [0, 60, 120, 180, 240, 300], [100] * 5 + [300])
        + make_orders("short", [0, 60, 120, 180, 240], [100] * 4 + [400])
        + make_orders(
            "future",
            [0, 60, 120, 180, 240, 300, 360],
            [100] * 5 + [400, 10000],
        )
    )

    amount_df = spark.createDataFrame(
        amount_rows,
        ["order_id", "customer_id", "order_datetime", "amount"],
    ).withColumn("seconds", F.col("order_datetime").cast("long"))

    history_window = (
        Window.partitionBy("customer_id")
        .orderBy("seconds")
        .rangeBetween(Window.unboundedPreceding, -1)
    )

    scored = (
        amount_df
        .withColumn("previous_count", F.count("*").over(history_window))
        .withColumn("previous_average", F.avg("amount").over(history_window))
    )

    amount_results = scored.filter(
        (F.col("previous_count") >= 5)
        & (F.col("amount") > 3 * F.col("previous_average"))
    )

    actual_amount = {
        row.order_id
        for row in amount_results.select("order_id").collect()
    }

    expected_amount = {"high_6", "future_6", "future_7"}

    assert actual_amount == expected_amount, (
        f"Montant : attendu {expected_amount}, obtenu {actual_amount}"
    )

    previous_average = (
        scored.filter(F.col("order_id") == "future_6")
        .select("previous_average")
        .first()[0]
    )

    assert previous_average == 100.0, (
        "Le montant actuel ou futur a contaminé la moyenne précédente."
    )

    print("OK : montant supérieur à 3 fois la moyenne détecté.")
    print("OK : montant égal à 3 fois la moyenne non signalé.")
    print("OK : historique de moins de 5 commandes non évalué.")
    print("OK : commandes actuelles et futures exclues de la moyenne.")
    print("Tous les tests ont réussi.")

finally:
    spark.stop()