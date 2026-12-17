import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "processed"
input_path = data_dir / "orders.csv"

if not input_path.is_file():
    raise FileNotFoundError(
        "Le fichier orders.csv est introuvable dans data/processed."
    )

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("CustomerSegmentation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    orders = (
        spark.read
        .option("header", True)
        .csv(str(input_path))
        .withColumn("amount", F.col("amount").cast("double"))
        .withColumn(
            "total_quantity",
            F.col("total_quantity").cast("long"),
        )
    )

    valid_orders = orders.filter(
        F.col("customer_id").isNotNull()
        & (F.trim(F.col("customer_id")) != "")
        & (F.col("amount") > 0)
        & (F.col("total_quantity") > 0)
    )

    # Une ligne par client.
    customers = (
        valid_orders
        .groupBy("customer_id")
        .agg(
            F.count("*").alias("order_count"),
            F.sum("amount").alias("total_spent"),
            F.avg("amount").alias("average_order_amount"),
            F.avg("total_quantity").alias("average_order_quantity"),
        )
        .cache()
    )

    customer_count = customers.count()
    print("Nombre de clients :", customer_count)

    if customer_count < 3:
        raise ValueError("Au moins 3 clients sont nécessaires.")

    # Réduire l'influence des valeurs très élevées.
    transformed = (
        customers
        .withColumn("log_order_count", F.log1p("order_count"))
        .withColumn(
            "log_average_amount",
            F.log1p("average_order_amount"),
        )
        .withColumn(
            "log_average_quantity",
            F.log1p("average_order_quantity"),
        )
    )

    feature_columns = [
        "log_order_count",
        "log_average_amount",
        "log_average_quantity",
    ]

    distinct_profiles = (
        transformed.select(*feature_columns)
        .distinct()
        .limit(3)
        .count()
    )

    if distinct_profiles < 3:
        raise ValueError(
            "Au moins 3 profils distincts sont nécessaires."
        )

    assembler = VectorAssembler(
        inputCols=feature_columns,
        outputCol="raw_features",
    )

    assembled = assembler.transform(transformed)

    # Mettre les variables sur des échelles comparables.
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=True,
        withStd=True,
    )

    scaler_model = scaler.fit(assembled)
    training_data = scaler_model.transform(assembled).cache()

    kmeans = KMeans(
        k=3,
        seed=42,
        maxIter=50,
        featuresCol="features",
        predictionCol="segment_id",
    )

    model = kmeans.fit(training_data)
    predictions = model.transform(training_data).cache()

    occupied_segments = (
        predictions.select("segment_id").distinct().count()
    )

    print("Nombre de groupes obtenus :", occupied_segments)

    if occupied_segments > 1:
        evaluator = ClusteringEvaluator(
            featuresCol="features",
            predictionCol="segment_id",
            metricName="silhouette",
            distanceMeasure="squaredEuclidean",
        )

        silhouette = evaluator.evaluate(predictions)
        print(f"Score silhouette : {silhouette:.4f}")
    else:
        print("Score silhouette non calculable : un seul groupe.")

    segments = predictions.select(
        "customer_id",
        "segment_id",
        "order_count",
        F.round("total_spent", 2).alias("total_spent"),
        F.round("average_order_amount", 2).alias(
            "average_order_amount"
        ),
        F.round("average_order_quantity", 2).alias(
            "average_order_quantity"
        ),
    ).cache()

    summary = (
        predictions
        .groupBy("segment_id")
        .agg(
            F.count("*").alias("customer_count"),
            F.round(F.avg("order_count"), 2).alias(
                "mean_order_count"
            ),
            F.round(F.avg("average_order_amount"), 2).alias(
                "mean_order_amount"
            ),
            F.round(F.avg("average_order_quantity"), 2).alias(
                "mean_order_quantity"
            ),
        )
        .orderBy("segment_id")
    )

    print("\nRésumé des groupes :")
    summary.show(truncate=False)

    print("\nExemples de clients :")
    segments.orderBy(
        "segment_id",
        F.desc("order_count"),
        "customer_id",
    ).show(20, truncate=False)

    assert segments.count() == customer_count
    assert (
        segments.select("customer_id").distinct().count()
        == customer_count
    )

    segments.orderBy("customer_id").toPandas().to_csv(
        data_dir / "customer_segments.csv",
        index=False,
        encoding="utf-8",
    )

    summary.toPandas().to_csv(
        data_dir / "segment_summary.csv",
        index=False,
        encoding="utf-8",
    )

    print("\nFichiers créés :")
    print("- customer_segments.csv")
    print("- segment_summary.csv")
    print("Chaque client appartient à un seul groupe.")

finally:
    spark.stop()
    