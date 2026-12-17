import sqlite3
from pathlib import Path

import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"
processed_dir = data_dir / "processed"
database_path = data_dir / "spark_orders.db"

id_types = {
    "order_id": "string",
    "customer_id": "string",
}

orders = pd.read_csv(
    processed_dir / "orders.csv",
    dtype=id_types,
)

customers = pd.read_csv(
    processed_dir / "customer_summary.csv",
    dtype={"customer_id": "string"},
)

alerts = pd.read_csv(
    processed_dir / "alerts_all.csv",
    dtype=id_types,
)

# SQLite : 1 = règle déclenchée, 0 = règle non déclenchée.
for column in ["frequency_alert", "amount_alert"]:
    normalized = (
        alerts[column]
        .astype("string")
        .str.lower()
        .map({"true": 1, "false": 0})
    )

    if normalized.isna().any():
        raise ValueError(f"Valeur booléenne invalide dans {column}.")

    alerts[column] = normalized.astype("int64")

# Vérification des identifiants et des liens entre les tables.
assert not customers["customer_id"].isna().any()
assert not orders[["order_id", "customer_id"]].isna().any().any()
assert not alerts[["order_id", "customer_id"]].isna().any().any()

assert not customers["customer_id"].duplicated().any()
assert not orders.duplicated(["order_id", "customer_id"]).any()
assert not alerts.duplicated(["order_id", "customer_id"]).any()

assert set(orders["customer_id"]).issubset(
    set(customers["customer_id"])
)

order_keys = set(
    orders[["order_id", "customer_id"]].itertuples(
        index=False, name=None
    )
)

alert_keys = set(
    alerts[["order_id", "customer_id"]].itertuples(
        index=False, name=None
    )
)

assert alert_keys.issubset(order_keys)

with sqlite3.connect(database_path) as connection:
    # Remplacement des tables de résultats à chaque exécution.
    customers.to_sql(
        "customers",
        connection,
        if_exists="replace",
        index=False,
        dtype={"customer_id": "TEXT"},
    )

    orders.to_sql(
        "orders",
        connection,
        if_exists="replace",
        index=False,
        dtype={"order_id": "TEXT", "customer_id": "TEXT"},
    )

    alerts.to_sql(
        "alerts",
        connection,
        if_exists="replace",
        index=False,
        dtype={"order_id": "TEXT", "customer_id": "TEXT"},
    )

    connection.executescript("""
        CREATE UNIQUE INDEX idx_customers_id
        ON customers(customer_id);

        CREATE UNIQUE INDEX idx_orders_key
        ON orders(order_id, customer_id);

        CREATE UNIQUE INDEX idx_alerts_key
        ON alerts(order_id, customer_id);

        CREATE INDEX idx_orders_customer
        ON orders(customer_id);
    """)

    print("Base de données créée : data/spark_orders.db")

    for table in ["customers", "orders", "alerts"]:
        count = connection.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(f"{table} : {count} lignes")

    summary = pd.read_sql_query("""
        SELECT
            COUNT(*) AS total_alerts,
            SUM(frequency_alert) AS frequency_alerts,
            SUM(amount_alert) AS amount_alerts
        FROM alerts
    """, connection)

    print("\nRésumé des alertes :")
    print(summary.to_string(index=False))