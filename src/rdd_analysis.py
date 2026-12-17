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
    .appName("RDDCustomerAnalysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    orders = (
        spark.read
        .option("header", True)
        .csv(str(data_dir / "orders.csv"))
        .withColumn(
            "total_quantity",
            F.col("total_quantity").cast("long"),
        )
        .cache()
    )

    # Chaque commande devient :
    # (customer_id, (1 commande, quantité achetée))
    customer_rdd = (
        orders
        .select("customer_id", "total_quantity")
        .rdd
        .map(
            lambda row: (
                row["customer_id"],
                (1, row["total_quantity"]),
            )
        )
    )

    # Addition des commandes et des quantités par client.
    totals_rdd = customer_rdd.reduceByKey(
        lambda a, b: (
            a[0] + b[0],
            a[1] + b[1],
        )
    )

    result_rdd = totals_rdd.map(
        lambda item: (
            item[0],
            item[1][0],
            item[1][1],
        )
    )

    summary = spark.createDataFrame(
        result_rdd,
        "customer_id string, order_count long, total_units long",
    ).cache()

    print("Nombre de clients analysés avec RDD :", summary.count())

    summary.orderBy(
        F.desc("order_count"), "customer_id"
    ).show(10, truncate=False)

    # Vérification indépendante avec Spark SQL.
    orders.createOrReplaceTempView("orders")

    sql_summary = spark.sql("""
        SELECT
            customer_id,
            COUNT(*) AS sql_order_count,
            SUM(total_quantity) AS sql_total_units
        FROM orders
        GROUP BY customer_id
    """)

    comparison = summary.join(
        sql_summary,
        "customer_id",
        "full_outer",
    )

    differences = comparison.filter(
        ~F.col("order_count").eqNullSafe(F.col("sql_order_count"))
        | ~F.col("total_units").eqNullSafe(F.col("sql_total_units"))
    )

    assert differences.count() == 0, (
        "Les résultats RDD et Spark SQL sont différents."
    )

    print("OK : résultats RDD identiques à Spark SQL.")

    summary.orderBy("customer_id").toPandas().to_csv(
        data_dir / "rdd_customer_summary.csv",
        index=False,
        encoding="utf-8",
    )

    print("Fichier rdd_customer_summary.csv créé.")

finally:
    spark.stop()