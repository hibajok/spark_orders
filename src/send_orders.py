import csv
import os
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

project_dir = Path(__file__).resolve().parent.parent
input_dir = project_dir / "data" / "stream_input"
staging_dir = project_dir / "data" / "stream_staging"

input_dir.mkdir(parents=True, exist_ok=True)
staging_dir.mkdir(parents=True, exist_ok=True)

batch_id = uuid4().hex
filename = f"orders_{batch_id}.csv"

temporary_path = staging_dir / filename
final_path = input_dir / filename

columns = [
    "order_id",
    "customer_id",
    "order_datetime",
    "amount",
    "total_quantity",
    "distinct_products",
    "line_count",
]

start = datetime.now().replace(microsecond=0)

rows = [
    [
        f"SIM_{batch_id}_1",
        "SIM_CLIENT_1",
        start.strftime("%Y-%m-%d %H:%M:%S"),
        "100.00",
        5,
        2,
        2,
    ],
    [
        f"SIM_{batch_id}_2",
        "SIM_CLIENT_2",
        (start + timedelta(seconds=30)).strftime("%Y-%m-%d %H:%M:%S"),
        "250.00",
        10,
        3,
        3,
    ],
    [
        f"SIM_{batch_id}_3",
        "SIM_CLIENT_1",
        (start + timedelta(seconds=60)).strftime("%Y-%m-%d %H:%M:%S"),
        "400.00",
        8,
        2,
        2,
    ],
]

with temporary_path.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(rows)

os.replace(temporary_path, final_path)

print("Fichier envoyé :", filename)
print("Nombre de commandes simulées :", len(rows))