import os
import sys

from pyspark.sql import SparkSession

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("TestSparkOrders")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

data = [
    ("Client_1", 150.0),
    ("Client_2", 250.0),
    ("Client_1", 100.0),
]

df = spark.createDataFrame(data, ["customer_id", "amount"])

df.groupBy("customer_id").sum("amount").show()

spark.stop()