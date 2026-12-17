import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "processed"
input_path = data_dir / "online_retail.csv"

if not input_path.is_file():
    raise FileNotFoundError(
        "online_retail.csv introuvable dans data/processed."
    )

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("ClientProductGraph")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    lines = (
        spark.read
        .option("header", True)
        .option("multiLine", True)
        .option("quote", '"')
        .option("escape", '"')
        .csv(str(input_path))
    )

    valid = (
        lines
        .withColumn("Quantity", F.col("Quantity").cast("int"))
        .withColumn("UnitPrice", F.col("UnitPrice").cast("decimal(18,4)"))
        .withColumn("CustomerID", F.trim(F.col("CustomerID")))
        .withColumn("StockCode", F.trim(F.col("StockCode")))
        .filter(
            F.col("CustomerID").isNotNull()
            & (F.col("CustomerID") != "")
            & F.col("StockCode").isNotNull()
            & (F.col("StockCode") != "")
            & ~F.upper(F.col("InvoiceNo")).startswith("C")
            & (F.col("Quantity") > 0)
            & (F.col("UnitPrice") > 0)
        )
        .cache()
    )

    print("Lignes valides :", valid.count())

    # Arêtes : un client a acheté un produit.
    edges = (
        valid
        .groupBy("CustomerID", "StockCode")
        .agg(
            F.countDistinct("InvoiceNo").alias("purchase_count"),
            F.sum("Quantity").alias("total_units"),
        )
        .withColumnRenamed("CustomerID", "src")
        .withColumnRenamed("StockCode", "dst")
        .cache()
    )

    edge_count = edges.count()

    clients = valid.select("CustomerID").distinct().count()

    products = (
        valid.select("StockCode", "Description")
        .groupBy("StockCode")
        .agg(F.first("Description", ignorenulls=True).alias("description"))
        .cache()
    )

    product_count = products.count()

    print("Sommets clients :", clients)
    print("Sommets produits :", product_count)
    print("Arêtes client-produit :", edge_count)

    assert edges.filter(
        F.col("src").isNull() | F.col("dst").isNull()
    ).count() == 0

    assert edges.select("src", "dst").distinct().count() == edge_count

    # Degré côté produit : nombre de clients distincts.
    product_degree = (
        edges
        .groupBy("dst")
        .agg(
            F.countDistinct("src").alias("client_count"),
            F.sum("total_units").alias("total_units"),
        )
        .withColumnRenamed("dst", "StockCode")
        .join(products, "StockCode", "left")
        .select(
            "StockCode",
            "description",
            "client_count",
            "total_units",
        )
        .cache()
    )

    # Degré côté client : nombre de produits distincts.
    client_degree = (
        edges
        .groupBy("src")
        .agg(
            F.countDistinct("dst").alias("product_count"),
            F.sum("total_units").alias("total_units"),
        )
        .withColumnRenamed("src", "customer_id")
        .cache()
    )

    print("\nProduits les plus partagés entre clients :")
    product_degree.orderBy(
        F.desc("client_count"), "StockCode"
    ).show(10, truncate=False)

    print("Clients les plus diversifiés :")
    client_degree.orderBy(
        F.desc("product_count"), "customer_id"
    ).show(10, truncate=False)

    assert product_degree.count() == product_count
    assert client_degree.count() == clients

    print(
        "Densité du graphe : "
        f"{2 * edge_count / (clients * product_count):.8f}"
    )

    edges.orderBy("src", "dst").toPandas().to_csv(
        data_dir / "graph_edges.csv",
        index=False,
        encoding="utf-8",
    )

    product_degree.orderBy(
        F.desc("client_count"), "StockCode"
    ).toPandas().to_csv(
        data_dir / "graph_product_degree.csv",
        index=False,
        encoding="utf-8",
    )

    client_degree.orderBy(
        F.desc("product_count"), "customer_id"
    ).toPandas().to_csv(
        data_dir / "graph_client_degree.csv",
        index=False,
        encoding="utf-8",
    )

    print("\nFichiers créés :")
    print("- graph_edges.csv")
    print("- graph_product_degree.csv")
    print("- graph_client_degree.csv")

finally:
    spark.stop()