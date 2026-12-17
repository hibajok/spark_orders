import os
import sys
import sqlite3
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    TimestampType,
    DecimalType,
    LongType,
)

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"

input_dir = data_dir / "stream_input"
checkpoint_dir = data_dir / "stream_sqlite_checkpoint"
database_path = data_dir / "spark_orders.db"

input_dir.mkdir(parents=True, exist_ok=True)

if not database_path.is_file():
    raise FileNotFoundError(
        "La base data/spark_orders.db est introuvable."
    )

jar_path = (
    Path.home()
    / ".ivy2"
    / "jars"
    / "com.globalmentor_hadoop-bare-naked-local-fs-0.1.0.jar"
)

if not jar_path.is_file():
    raise FileNotFoundError(
        "La bibliotheque GlobalMentor est introuvable."
    )

# Les montants sont stockés en centimes pour éviter
# les imprécisions des nombres flottants.
with sqlite3.connect(database_path) as connection:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS stream_orders (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            order_datetime TEXT NOT NULL,
            amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
            total_quantity INTEGER NOT NULL CHECK (total_quantity > 0),
            distinct_products INTEGER NOT NULL
                CHECK (distinct_products > 0),
            line_count INTEGER NOT NULL CHECK (line_count > 0)
        )
    """)

schema = StructType([
    StructField("order_id", StringType(), True),
    StructField("customer_id", StringType(), True),
    StructField("order_datetime", TimestampType(), True),
    StructField("amount", DecimalType(18, 2), True),
    StructField("total_quantity", LongType(), True),
    StructField("distinct_products", LongType(), True),
    StructField("line_count", LongType(), True),
])


def save_batch(batch_df, batch_id):
    received = 0
    invalid = 0
    inserted = 0
    duplicates = 0

    with sqlite3.connect(database_path, timeout=30) as connection:
        for row in batch_df.toLocalIterator():
            received += 1

            if any(value is None for value in row):
                invalid += 1
                continue

            order_id = row["order_id"].strip()
            customer_id = row["customer_id"].strip()

            if (
                not order_id
                or not customer_id
                or row["amount"] <= 0
                or row["total_quantity"] <= 0
                or row["distinct_products"] <= 0
                or row["line_count"] <= 0
            ):
                invalid += 1
                continue

            values = (
                order_id,
                customer_id,
                row["order_datetime"].strftime("%Y-%m-%d %H:%M:%S"),
                int(row["amount"] * 100),
                row["total_quantity"],
                row["distinct_products"],
                row["line_count"],
            )

            previous = connection.execute(
                """
                SELECT
                    order_id, customer_id, order_datetime,
                    amount_cents, total_quantity,
                    distinct_products, line_count
                FROM stream_orders
                WHERE order_id = ?
                """,
                (order_id,),
            ).fetchone()

            if previous is not None:
                if previous != values:
                    raise ValueError(
                        f"Commande {order_id} reçue avec "
                        "des informations différentes."
                    )

                duplicates += 1
                continue

            connection.execute(
                """
                INSERT INTO stream_orders (
                    order_id, customer_id, order_datetime,
                    amount_cents, total_quantity,
                    distinct_products, line_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )

            inserted += 1

    # Ce message apparaît après la validation de la transaction.
    print(
        f"Batch {batch_id} : "
        f"{received} recues | "
        f"{inserted} ajoutees | "
        f"{duplicates} doublons ignores | "
        f"{invalid} invalides exclues",
        flush=True,
    )


spark = None
query = None

try:
    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("StreamOrdersSQLite")
        .config("spark.driver.extraClassPath", str(jar_path))
        .config("spark.executor.extraClassPath", str(jar_path))
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()

    class_loader = (
        spark.sparkContext._jvm.java.lang.Thread
        .currentThread()
        .getContextClassLoader()
    )

    hadoop_conf.setClassLoader(class_loader)

    hadoop_conf.getClassByName(
        "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem"
    )

    hadoop_conf.set(
        "fs.file.impl",
        "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem",
    )

    hadoop_conf.setBoolean("fs.file.impl.disable.cache", True)

    hadoop_conf.set(
        "spark.sql.streaming.checkpointFileManagerClass",
        "org.apache.spark.sql.execution.streaming."
        "FileSystemBasedCheckpointFileManager",
    )

    incoming_orders = (
        spark.readStream
        .schema(schema)
        .option("header", True)
        .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
        .option("maxFilesPerTrigger", 1)
        .option("mode", "FAILFAST")
        .csv(input_dir.as_uri())
    )

    query = (
        incoming_orders.writeStream
        .foreachBatch(save_batch)
        .outputMode("append")
        .option("checkpointLocation", checkpoint_dir.as_uri())
        .trigger(processingTime="5 seconds")
        .start()
    )

    print("Streaming SQLite demarre.", flush=True)
    print("Arret : Ctrl + C.", flush=True)

    query.awaitTermination()

except KeyboardInterrupt:
    print("\nArret demande.", flush=True)

finally:
    try:
        if query is not None:
            query.stop()
    finally:
        if spark is not None:
            spark.stop()