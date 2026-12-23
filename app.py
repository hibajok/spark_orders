import sqlite3
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Spark Orders",
    page_icon=None,
    layout="wide",
)

project_dir = Path(__file__).resolve().parent
database_path = project_dir / "data" / "spark_orders.db"

st.title("Analyse des commandes atypiques")
st.caption("Apache Spark • Spark SQL • SQLite")

st.info(
    "Les alertes indiquent des comportements à vérifier. "
    "Elles ne constituent pas une preuve de fraude."
)

if not database_path.exists():
    st.error(
        "Base de données introuvable. "
        "Exécutez d'abord src/create_database.py."
    )
    st.stop()


@st.cache_data
def load_data(database_uri, modified_at):
    with sqlite3.connect(database_uri, uri=True) as connection:
        orders = pd.read_sql_query("SELECT * FROM orders", connection)
        customers = pd.read_sql_query(
            "SELECT * FROM customers", connection
        )
        alerts = pd.read_sql_query("SELECT * FROM alerts", connection)

    orders["order_datetime"] = pd.to_datetime(
        orders["order_datetime"]
    )
    alerts["order_datetime"] = pd.to_datetime(
        alerts["order_datetime"]
    )

    return orders, customers, alerts


database_uri = database_path.as_uri() + "?mode=ro"

orders, customers, alerts = load_data(
    database_uri,
    database_path.stat().st_mtime_ns,
)

if st.sidebar.button("Actualiser les données"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.header("Filtres des alertes")

ALL_ALERTS_LABEL = "Toutes"
FREQUENCY_ALERT_LABEL = "Fréquence élevée"
AMOUNT_ALERT_LABEL = "Montant inhabituel"
BOTH_RULES_LABEL = "Les deux règles"
CSV_MIME_TYPE = "text/csv"

rule_filter = st.sidebar.selectbox(
    "Type d'alerte",
    [
        ALL_ALERTS_LABEL,
        FREQUENCY_ALERT_LABEL,
        AMOUNT_ALERT_LABEL,
        BOTH_RULES_LABEL,
    ],
)

customer_filter = st.sidebar.text_input(
    "Identifiant du client",
    placeholder="Exemple : 15061",
).strip()

filtered = alerts.copy()

if rule_filter == FREQUENCY_ALERT_LABEL:
    filtered = filtered[filtered["frequency_alert"] == 1]
elif rule_filter == AMOUNT_ALERT_LABEL:
    filtered = filtered[filtered["amount_alert"] == 1]
elif rule_filter == BOTH_RULES_LABEL:
    filtered = filtered[
        (filtered["frequency_alert"] == 1)
        & (filtered["amount_alert"] == 1)
    ]

if customer_filter:
    filtered = filtered[
        filtered["customer_id"] == customer_filter
    ]

st.subheader("Vue globale — toutes les données")

alert_rate = (
    100 * len(alerts) / len(orders)
    if len(orders) > 0
    else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Commandes", f"{len(orders):,}".replace(",", " "))
col2.metric("Clients", f"{len(customers):,}".replace(",", " "))
col3.metric("Commandes signalées", len(alerts))
col4.metric("Taux de signalement", f"{alert_rate:.2f} %")

st.caption(
    "Le taux de signalement n'est ni un taux de fraude "
    "ni une mesure de précision."
)

tab1, tab2, tab3 = st.tabs([
    "Alertes",
    "Activité",
    "Clients",
])

with tab1:
    st.subheader("Alertes après application des filtres")
    st.write(f"Commandes affichées : **{len(filtered)}**")

    if filtered.empty:
        st.warning("Aucune alerte ne correspond aux filtres.")
    else:
        displayed = filtered.sort_values(
            ["order_datetime", "order_id"],
            ascending=[False, True],
        )

        st.dataframe(
            displayed,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Télécharger les alertes filtrées",
            data=displayed.to_csv(index=False).encode("utf-8-sig"),
            file_name="alertes_filtrees.csv",
            mime="text/csv",
        )

    st.caption(
        "rule_count est le nombre de règles déclenchées, "
        "pas un score de probabilité de fraude."
    )

with tab2:
    st.subheader("Nombre de commandes par mois — données globales")

    monthly_orders = (
        orders.set_index("order_datetime")
        .resample("MS")
        .size()
        .rename("Commandes")
    )

    st.bar_chart(monthly_orders)

    st.subheader("Répartition globale des règles déclenchées")

    rule_counts = pd.DataFrame({
        "Règle": [FREQUENCY_ALERT_LABEL, AMOUNT_ALERT_LABEL],
        "Commandes": [
            int(alerts["frequency_alert"].sum()),
            int(alerts["amount_alert"].sum()),
        ],
    }).set_index("Règle")

    st.bar_chart(rule_counts)

    st.caption(
        "Une commande peut déclencher plusieurs règles. "
        "Les filtres de la barre latérale ne concernent que l'onglet Alertes."
    )

with tab3:
    st.subheader("Les 20 clients avec les achats les plus élevés")

    top_customers = customers.sort_values(
        "total_spent",
        ascending=False,
    ).head(20)

    st.dataframe(
        top_customers,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Les montants correspondent aux ventes retenues après nettoyage, "
        "sans déduction des retours et annulations exclus."
    )
    st.subheader("Segmentation des clients — MLlib / K-means")

with sqlite3.connect(database_uri, uri=True) as connection:
    table_exists = connection.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name = 'customer_segments'
    """).fetchone()

    if table_exists:
        customer_segments = pd.read_sql_query(
            "SELECT * FROM customer_segments",
            connection,
        )

if not table_exists:
    st.warning(
        "Segmentation indisponible. "
        "Exécutez src/save_segments.py."
    )
else:
    segment_counts = (
        customer_segments
        .groupby("segment_name")
        .size()
        .rename("Nombre de clients")
    )

    st.bar_chart(segment_counts)

    selected_segment = st.selectbox(
        "Choisir un groupe de clients",
        ["Tous les groupes"]
        + sorted(customer_segments["segment_name"].unique().tolist()),
    )

    visible_segments = customer_segments.copy()

    if selected_segment != "Tous les groupes":
        visible_segments = visible_segments[
            visible_segments["segment_name"] == selected_segment
        ]

    st.write(f"Clients affichés : **{len(visible_segments)}**")

    st.dataframe(
        visible_segments.sort_values(
            "order_count",
            ascending=False,
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Ces groupes décrivent les habitudes d'achat historiques. "
        "Ils ne représentent pas des niveaux de risque de fraude. "
        "Les filtres des alertes ne s'appliquent pas à cette section."
    )
    st.subheader("Fiche détaillée du client")

detail_customer_id = st.text_input(
    "Saisir l'identifiant du client à consulter",
    placeholder="Exemple : 15061",
    key="detail_customer_id",
).strip()

if not detail_customer_id:
    st.caption("Saisissez un identifiant pour afficher sa fiche.")
else:
    with sqlite3.connect(database_uri, uri=True) as connection:
        client = pd.read_sql_query(
            """
            SELECT *
            FROM customers
            WHERE customer_id = ?
            """,
            connection,
            params=(detail_customer_id,),
        )

        if not client.empty:
            client_orders = pd.read_sql_query(
                """
                SELECT *
                FROM orders
                WHERE customer_id = ?
                ORDER BY order_datetime, order_id
                """,
                connection,
                params=(detail_customer_id,),
            )

            client_alerts = pd.read_sql_query(
                """
                SELECT *
                FROM alerts
                WHERE customer_id = ?
                ORDER BY order_datetime DESC, order_id
                """,
                connection,
                params=(detail_customer_id,),
            )

            segments_exist = connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                  AND name = 'customer_segments'
                """
            ).fetchone()

            client_segment = pd.DataFrame()

            if segments_exist:
                client_segment = pd.read_sql_query(
                    """
                    SELECT segment_id, segment_name
                    FROM customer_segments
                    WHERE customer_id = ?
                    """,
                    connection,
                    params=(detail_customer_id,),
                )

    if client.empty:
        st.warning("Aucun client ne correspond à cet identifiant.")
    else:
        client_orders["order_datetime"] = pd.to_datetime(
            client_orders["order_datetime"]
        )

        client_alerts["order_datetime"] = pd.to_datetime(
            client_alerts["order_datetime"]
        )

        st.write(f"### Client {detail_customer_id}")

        d1, d2, d3, d4 = st.columns(4)

        total_spent = client_orders["amount"].sum()
        average_amount = client_orders["amount"].mean()

        d1.metric("Nombre de commandes", len(client_orders))
        d2.metric("Achats retenus (£)", f"{total_spent:,.2f}")
        d3.metric("Panier moyen (£)", f"{average_amount:,.2f}")
        d4.metric("Commandes signalées", len(client_alerts))

        st.caption(
            "Montants en livres sterling. Les retours et annulations "
            "exclus du nettoyage ne sont pas déduits de ces totaux."
        )

        if not client_segment.empty:
            segment = client_segment.iloc[0]

            st.info(
                f"Groupe {int(segment['segment_id'])} : "
                f"{segment['segment_name']}. "
                "Ce groupe décrit le comportement d'achat, pas le risque de fraude."
            )
        else:
            st.caption(
                "Groupe indisponible. La segmentation doit être "
                "enregistrée dans la table customer_segments."
            )

        detail_orders_tab, detail_alerts_tab, detail_chart_tab = st.tabs([
            "Commandes du client",
            "Alertes du client",
            "Évolution des achats",
        ])

        with detail_orders_tab:
            st.dataframe(
                client_orders,
                width="stretch",
                hide_index=True,
            )

        with detail_alerts_tab:
            if client_alerts.empty:
                st.info(
                    "Aucune commande signalée par les règles actuelles. "
                    "Cela ne garantit pas l'absence d'anomalie."
                )
            else:
                st.dataframe(
                    client_alerts,
                    width="stretch",
                    hide_index=True,
                )

                st.download_button(
                    "Télécharger les alertes de ce client",
                    data=client_alerts.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"alertes_client_{detail_customer_id}.csv",
                    mime="text/csv",
                    key="download_client_alerts",
                )

        with detail_chart_tab:
            monthly_spending = (
                client_orders
                .set_index("order_datetime")["amount"]
                .resample("MS")
                .sum()
                .rename("Montant mensuel (£)")
            )

            st.bar_chart(monthly_spending)

            st.caption(
                "Les mois sans achat entre la première et la dernière "
                "commande apparaissent avec un montant nul."
            )
st.subheader("Revue humaine des alertes")

review_statuses = [
    "À vérifier",
    "Expliqué",
    "À investiguer",
]

# Table indépendante des résultats calculés par Spark.
with sqlite3.connect(database_path) as connection:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS alert_reviews (
            order_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            review_status TEXT NOT NULL
                CHECK (
                    review_status IN (
                        'À vérifier',
                        'Expliqué',
                        'À investiguer'
                    )
                ),
            review_note TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (order_id, customer_id)
        )
    """)

    reviewable_alerts = pd.read_sql_query("""
        SELECT order_id, customer_id, amount, alert_reasons
        FROM alerts
        ORDER BY order_datetime DESC, order_id
    """, connection)

if reviewable_alerts.empty:
    st.info("Aucune alerte disponible pour la revue.")
else:
    alert_options = list(
        reviewable_alerts[["order_id", "customer_id"]]
        .itertuples(index=False, name=None)
    )

    selected_alert = st.selectbox(
        "Choisir une commande signalée",
        options=alert_options,
        format_func=lambda item: (
            f"Commande {item[0]} — Client {item[1]}"
        ),
        key="review_selected_alert",
    )

    selected_order, selected_customer = selected_alert

    selected_details = reviewable_alerts[
        (reviewable_alerts["order_id"] == selected_order)
        & (reviewable_alerts["customer_id"] == selected_customer)
    ].iloc[0]

    st.write(f"**Motif :** {selected_details['alert_reasons']}")
    st.write(f"**Montant :** {selected_details['amount']:.2f} £")

    with sqlite3.connect(database_path) as connection:
        existing_review = connection.execute(
            """
            SELECT review_status, review_note, updated_at
            FROM alert_reviews
            WHERE order_id = ? AND customer_id = ?
            """,
            (selected_order, selected_customer),
        ).fetchone()

    current_status = (
        existing_review[0] if existing_review else "À vérifier"
    )
    current_note = existing_review[1] if existing_review else ""

    if existing_review:
        st.caption(
            f"Dernière modification : {existing_review[2]} (UTC)"
        )

    with st.form(
        key=f"review_form_{selected_order}_{selected_customer}"
    ):
        new_status = st.selectbox(
            "État de la revue",
            review_statuses,
            index=review_statuses.index(current_status),
        )

        new_note = st.text_area(
            "Note de revue",
            value=current_note,
            placeholder="Exemple : achat en gros confirmé.",
            max_chars=2000,
        )

        submitted = st.form_submit_button("Enregistrer la revue")

    if submitted:
        updated_at = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )

        with sqlite3.connect(database_path) as connection:
            alert_exists = connection.execute(
                """
                SELECT 1
                FROM alerts
                WHERE order_id = ? AND customer_id = ?
                """,
                (selected_order, selected_customer),
            ).fetchone()

            if alert_exists:
                connection.execute(
                    """
                    INSERT INTO alert_reviews (
                        order_id,
                        customer_id,
                        review_status,
                        review_note,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(order_id, customer_id)
                    DO UPDATE SET
                        review_status = excluded.review_status,
                        review_note = excluded.review_note,
                        updated_at = excluded.updated_at
                    """,
                    (
                        selected_order,
                        selected_customer,
                        new_status,
                        new_note.strip(),
                        updated_at,
                    ),
                )

        if alert_exists:
            st.success("Revue enregistrée.")
        else:
            st.error(
                "Cette commande n'est plus dans les alertes. "
                "Actualisez les données."
            )

    with sqlite3.connect(database_path) as connection:
        review_summary = pd.read_sql_query("""
            SELECT
                a.order_id,
                a.customer_id,
                a.amount,
                a.alert_reasons,
                COALESCE(r.review_status, 'À vérifier') AS review_status,
                COALESCE(r.review_note, '') AS review_note,
                r.updated_at
            FROM alerts AS a
            LEFT JOIN alert_reviews AS r
                ON a.order_id = r.order_id
                AND a.customer_id = r.customer_id
            ORDER BY a.order_datetime DESC, a.order_id
        """, connection)

    st.write("**État des revues des alertes actuelles**")

    st.dataframe(
        review_summary,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Télécharger le suivi des revues",
        data=review_summary.to_csv(index=False).encode("utf-8-sig"),
        file_name="revues_alertes.csv",
        mime="text/csv",
        key="download_alert_reviews",
    )

st.caption(
    "La revue ne modifie pas les règles de détection. "
    "Une alerte expliquée reste conservée dans les résultats."
)
st.subheader("Commandes reçues par Streaming")

if st.button(
    "Actualiser les commandes Streaming",
    key="refresh_stream_orders",
):
    st.rerun()

with sqlite3.connect(database_uri, uri=True) as connection:
    stream_table_exists = connection.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name = 'stream_orders'
    """).fetchone()

    if stream_table_exists:
        stream_data = pd.read_sql_query("""
            SELECT
                order_id,
                customer_id,
                order_datetime,
                amount_cents,
                total_quantity,
                distinct_products,
                line_count
            FROM stream_orders
            ORDER BY order_datetime DESC, order_id
        """, connection)

if not stream_table_exists:
    st.info(
        "La table stream_orders n'existe pas encore. "
        "Lancez src/stream_orders.py."
    )
elif stream_data.empty:
    st.info("Aucune commande Streaming enregistrée.")
else:
    stream_data["order_datetime"] = pd.to_datetime(
        stream_data["order_datetime"]
    )

    stream_data["amount"] = stream_data["amount_cents"] / 100

    s1, s2, s3 = st.columns(3)

    s1.metric("Commandes Streaming", len(stream_data))
    s2.metric(
        "Clients dans le flux",
        stream_data["customer_id"].nunique(),
    )
    s3.metric(
        "Montant total reçu (£)",
        f"{int(stream_data['amount_cents'].sum()) / 100:,.2f}",
    )

    displayed_stream = stream_data.drop(columns=["amount_cents"])

    st.dataframe(
        displayed_stream,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Télécharger les commandes Streaming",
        data=displayed_stream.to_csv(index=False).encode("utf-8-sig"),
        file_name="commandes_streaming.csv",
        mime="text/csv",
        key="download_stream_orders",
    )

st.caption(
    "Ces commandes sont simulées et conservées séparément "
    "des commandes historiques. Les règles d'alerte historiques "
    "ne sont pas encore appliquées à ce flux."
)
#Streaming
st.subheader("Commandes reçues par Streaming")

if st.button("Actualiser les commandes Streaming", key="refresh_stream"):
    st.rerun()

with sqlite3.connect(database_uri, uri=True) as connection:
    stream_exists = connection.execute("""
        SELECT name FROM sqlite_master
        WHERE type = 'table' AND name = 'stream_orders'
    """).fetchone()

    if stream_exists:
        stream_data = pd.read_sql_query("""
            SELECT order_id, customer_id, order_datetime,
                   amount_cents, total_quantity,
                   distinct_products, line_count
            FROM stream_orders
            ORDER BY order_datetime DESC, order_id
        """, connection)

if not stream_exists:
    st.info("Table stream_orders absente. Lancez src/stream_orders.py.")
elif stream_data.empty:
    st.info("Aucune commande Streaming enregistrée.")
else:
    stream_data["order_datetime"] = pd.to_datetime(
        stream_data["order_datetime"]
    )

    stream_data["amount"] = stream_data["amount_cents"] / 100

    s1, s2, s3 = st.columns(3)

    s1.metric("Commandes Streaming", len(stream_data))
    s2.metric("Clients du flux", stream_data["customer_id"].nunique())
    s3.metric(
        "Montant total reçu (£)",
        f"{stream_data['amount_cents'].sum() / 100:,.2f}",
    )

    st.dataframe(
        stream_data.drop(columns=["amount_cents"]),
        width="stretch",
        hide_index=True,
    )

st.caption(
    "Commandes simulées, stockées séparément de l'historique. "
    "Les règles d'alerte ne sont pas encore appliquées à ce flux."
)
# le graphe 
st.subheader("Graphe clients–produits")

product_path = project_dir / "data" / "processed" / "graph_product_degree.csv"
client_path = project_dir / "data" / "processed" / "graph_client_degree.csv"

if not (product_path.is_file() and client_path.is_file()):
    st.info("Lancez src/graph_analysis.py pour générer le graphe.")
else:
    product_degree = pd.read_csv(
        product_path, dtype={"StockCode": "string"}
    )
    client_degree = pd.read_csv(
        client_path, dtype={"customer_id": "string"}
    )

    g1, g2 = st.columns(2)
    g1.metric("Produits du graphe", len(product_degree))
    g2.metric("Clients du graphe", len(client_degree))

    st.write("**Top 10 des produits les plus partagés**")

    top_products = (
        product_degree.nlargest(10, "client_count")
        .set_index("StockCode")["client_count"]
        .rename("Nombre de clients")
    )

    st.bar_chart(top_products)

    st.write("**Top 10 des clients les plus diversifiés**")

    st.dataframe(
        client_degree.nlargest(10, "product_count"),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Le degré mesure le nombre de clients par produit "
        "ou de produits par client. Il ne s'agit pas d'un score de fraude."
    )
    st.subheader("Graphe clients–produits")

degree_products_path = project_dir / "data" / "processed" / "graph_product_degree.csv"
degree_clients_path = project_dir / "data" / "processed" / "graph_client_degree.csv"
pagerank_path = project_dir / "data" / "processed" / "graph_pagerank_products.csv"

if not (degree_products_path.is_file() and degree_clients_path.is_file()):
    st.info("Lancez src/graph_analysis.py pour générer le graphe.")
else:
    product_degree = pd.read_csv(
        degree_products_path,
        dtype={"StockCode": "string"},
    )

    client_degree = pd.read_csv(
        degree_clients_path,
        dtype={"customer_id": "string"},
    )

    g1, g2, g3 = st.columns(3)

    g1.metric("Produits du graphe", len(product_degree))
    g2.metric("Clients du graphe", len(client_degree))
    g3.metric(
        "Arêtes client–produit",
        f"{int(product_degree['client_count'].sum()):,}".replace(",", " "),
    )

    st.caption(
        "Graphe biparti : degré = nombre de clients par produit "
        "ou nombre de produits par client. "
        "Ce n'est pas un score de fraude."
    )

    st.write("**Top 10 des produits les plus partagés entre clients**")

    top_products = (
        product_degree.nlargest(10, "client_count")
        .set_index("StockCode")["client_count"]
        .rename("Nombre de clients")
    )

    st.bar_chart(top_products)

    degree_tab, clients_tab, pagerank_tab = st.tabs([
        "Degrés des produits",
        "Clients les plus diversifiés",
        "PageRank",
    ])

    with degree_tab:
        st.dataframe(
            product_degree.sort_values(
                "client_count",
                ascending=False,
            ),
            width="stretch",
            hide_index=True,
        )

    with clients_tab:
        st.dataframe(
            client_degree.nlargest(10, "product_count"),
            width="stretch",
            hide_index=True,
        )

    with pagerank_tab:
        if not pagerank_path.is_file():
            st.info(
                "Lancez src/graphframes_v2.py pour calculer le PageRank."
            )
        else:
            ranks = pd.read_csv(pagerank_path)

            ranks["StockCode"] = (
                ranks["id"].str.replace("P_", "", regex=False)
            )

            ranks = ranks[["StockCode", "pagerank"]].sort_values(
                "pagerank",
                ascending=False,
            )

            st.dataframe(
                ranks,
                width="stretch",
                hide_index=True,
            )

            st.caption(
                "PageRank mesure l'importance d'un produit "
                "dans le réseau d'achats. "
                "Composantes connexes : 1 seule composante "
                "de 8 003 sommets, donc non discriminante. "
                "Certains codes (POST, M, DOT) ne sont pas des produits."
            )