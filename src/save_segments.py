import sqlite3
from pathlib import Path

import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"

database_path = data_dir / "spark_orders.db"
segments_path = data_dir / "processed" / "customer_segments.csv"

if not database_path.is_file():
    raise FileNotFoundError("La base spark_orders.db est introuvable.")

if not segments_path.is_file():
    raise FileNotFoundError(
        "Exécutez d'abord src/segment_customers.py."
    )

segments = pd.read_csv(
    segments_path,
    dtype={"customer_id": "string"},
)

segment_names = {
    0: "Clients occasionnels à gros paniers",
    1: "Clients occasionnels à petits paniers",
    2: "Clients fréquents",
}

segments["segment_name"] = segments["segment_id"].map(segment_names)

assert not segments["customer_id"].isna().any()
assert not segments["customer_id"].duplicated().any()
assert not segments["segment_name"].isna().any()

with sqlite3.connect(database_path) as connection:
    customers = pd.read_sql_query(
        "SELECT customer_id FROM customers",
        connection,
    )

    assert set(segments["customer_id"]) == set(
        customers["customer_id"].astype(str)
    ), "Les clients des segments ne correspondent pas à la base."

    # Remplace uniquement la table de segmentation.
    segments.to_sql(
        "customer_segments",
        connection,
        if_exists="replace",
        index=False,
        dtype={"customer_id": "TEXT"},
    )

    connection.execute("""
        CREATE UNIQUE INDEX idx_segments_customer
        ON customer_segments(customer_id)
    """)

    summary = pd.read_sql_query("""
        SELECT
            segment_id,
            segment_name,
            COUNT(*) AS customer_count,
            ROUND(AVG(order_count), 2) AS mean_order_count,
            ROUND(AVG(average_order_amount), 2) AS mean_order_amount,
            ROUND(AVG(average_order_quantity), 2) AS mean_order_quantity
        FROM customer_segments
        GROUP BY segment_id, segment_name
        ORDER BY segment_id
    """, connection)

    print("Table customer_segments enregistrée.")
    print("Nombre de clients :", len(segments))
    print(summary.to_string(index=False))