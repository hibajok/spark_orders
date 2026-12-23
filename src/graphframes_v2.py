import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from graphframes import GraphFrame

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["PYSPARK_SUBMIT_ARGS"] = "--driver-memory 4g pyspark-shell"

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"
processed_dir = data_dir / "processed"

edges_path = processed_dir / "graph_edges.csv"
checkpoint_dir = data_dir / "graph_checkpoint"

if not edges_path.is_file():
    raise FileNotFoundError("Executez d'abord src/graph_analysis.py.")

graphframes_jar = (
    data_dir / "jars" / "graphframes-0.8.3-spark3.5-s_2.12.jar"
)

bare_jar = (
    Path.home()
    / ".ivy2"
    / "jars"
    / "com.globalmentor_hadoop-bare-naked-local-fs-0.1.0.jar"
)

for jar in (graphframes_jar, bare_jar):
    if not jar.is_file():
        raise FileNotFoundError(f"Jar introuvable : {jar}")

checkpoint_dir.mkdir(parents=True, exist_ok=True)

classpath = os.pathsep.join(
    str(path) for path in (graphframes_jar, bare_jar)
)

spark = None

try:
    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("GraphFramesAnalysis")
        .config("spark.driver.extraClassPath", classpath)
        .config("spark.executor.extraClassPath", classpath)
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

    hadoop_conf.set(
        "fs.file.impl",
        "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem",
    )

    hadoop_conf.setBoolean("fs.file.impl.disable.cache", True)

    spark.sparkContext.setCheckpointDir(str(checkpoint_dir))
    print("Checkpoint dir :", spark.sparkContext.getCheckpointDir())

    print("GraphFrames charge.")

    raw_edges = (
        spark.read
        .option("header", True)
        .csv(str(edges_path))
        .select(
            F.concat(F.lit("C_"), F.col("src")).alias("src"),
            F.concat(F.lit("P_"), F.col("dst")).alias("dst"),
            F.col("purchase_count").cast("int").alias("purchase_count"),
            F.col("total_units").cast("long").alias("total_units"),
        )
    )

    client_vertices = (
        raw_edges.select(F.col("src").alias("id"))
        .distinct()
        .withColumn("type", F.lit("client"))
    )

    product_vertices = (
        raw_edges.select(F.col("dst").alias("id"))
        .distinct()
        .withColumn("type", F.lit("product"))
    )

    vertices = client_vertices.unionByName(product_vertices)

    graph = GraphFrame(vertices, raw_edges).cache()

    print("Sommets :", graph.vertices.count())
    print("Aretes :", graph.edges.count())

    # Variante GraphX : evite l'explosion du plan DataFrame.
    components = graph.connectedComponents(
        algorithm="graphx"
    ).cache()

    component_sizes = (
        components.groupBy("component")
        .agg(F.count("*").alias("vertex_count"))
        .orderBy(F.desc("vertex_count"))
    )

    component_count = component_sizes.count()
    component_sizes.show(10, truncate=False)

    print("Nombre de composantes connexes :", component_count)

    ranks = graph.pageRank(
        resetProbability=0.15,
        maxIter=5,
    ).vertices

    print("Produits les mieux classes par PageRank :")

    top_products = (
        ranks.filter(F.col("type") == "product")
        .orderBy(F.desc("pagerank"), "id")
        .limit(10)
    )

    top_products.show(truncate=False)

    component_sizes.limit(100).toPandas().to_csv(
        processed_dir / "graph_components.csv",
        index=False,
        encoding="utf-8",
    )

    top_products.toPandas().to_csv(
        processed_dir / "graph_pagerank_products.csv",
        index=False,
        encoding="utf-8",
    )

    print("Fichiers crees :")
    print("- graph_components.csv")
    print("- graph_pagerank_products.csv")

finally:
    if spark is not None:
        spark.stop()