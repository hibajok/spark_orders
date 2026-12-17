# Détection de comportements d'achat atypiques — Apache Spark

> **Statut : Compte rendu intermédiaire / En cours de finalisation**  
> Ce projet vise à repérer les commandes e-commerce atypiques (fréquence ou montant inhabituels) à vérifier, sans conclure automatiquement à une fraude. Il ne s'agit pas encore d'une application complète validée en production.

## 1. Objectif et périmètre des données

Dans un commerce électronique, des commandes rapprochées dans le temps ou un montant nettement supérieur aux habitudes d'un client peuvent correspondre à un achat légitime ou justifier une vérification.

Le projet s'appuie sur le jeu **Online Retail** (UCI), converti de `.xlsx` vers `.csv` pour traitement avec Apache Spark. Une ligne correspond à un article ; les commandes sont agrégées par le couple `InvoiceNo + CustomerID` (montants en **GBP**, sans labels de fraude ni adresse de livraison, et hors annulations/retours).

| Indicateur | Résultat confirmé |
| :--- | :---: |
| Lignes du fichier initial | 541 909 |
| Lignes retenues (périmètre ventes retenues) | 397 884 |
| Lignes exclues | 144 025 |
| Commandes agrégées (`orders`) | 18 532 |
| Clients (`customers`) | 4 338 |

## 2. Architecture et technologies

Pipeline principal envisagé :

`Excel → CSV → Spark DataFrames / Spark SQL → Commandes & Clients → Règles d'alerte → SQLite`

Branches et modules exploratoires / complémentaires :
- **RDD** : vérification des agrégations (`map` / `reduceByKey`).
- **Spark Structured Streaming** : réception de fichiers CSV.
- **MLlib (K-means)** : segmentation clients.
- **Streamlit** : interface de consultation (lancement/exécution intégrée à confirmer).
- **GraphX / GraphFrames (Scala)** : réseau clients-produits (planifié).

**Stack technique :**
- Environnement local : Windows 10, VS Code
- Langages & moteur : Python 3.11.9, Java 17, PySpark 3.5.3
- Traitement & stockage : `pandas`, `openpyxl`, SQLite (local)

## 3. Règles de détection batch et résultats

Deux règles explicites sont appliquées sur l'historique des commandes d'un client :

1. **Fréquence de commandes :** plus de **5 commandes** (au moins 6) dans une fenêtre de **600 secondes** (bornes incluses : 600 s inclus, 601 s exclu) → **2 commandes signalées**.
2. **Montant inhabituel :** montant strictement supérieur à **3×** la moyenne des commandes **strictement antérieures** du même client, avec au moins **5 commandes antérieures** (commande courante, commandes simultanées et commandes futures exclues) → **182 commandes signalées**.

- **Chevauchement entre les deux règles :** 0
- **Commandes distinctes signalées (`alerts`) :** 184 (soit ~0,99 % des 18 532 commandes)

> *Note :* Ce taux n'est ni une mesure de précision ni un taux de fraude, et les seuils actuels sont des paramètres d'expérimentation.

## 4. État d'avancement

### Confirmé
- Préparation des données et agrégations : **397 884** lignes retenues, **18 532** commandes, **4 338** clients.
- Règles batch et tests synthétiques sur cas limites : **184** alertes distinctes (des tests directs supplémentaires sur les fonctions exécutées restent prévus).
- Persistance batch SQLite : tables `customers` (4 338), `orders` (18 532) et `alerts` (184).
- Contrôles RDD cohérents avec les agrégations SQL.
- Segmentation K-means ($k=3$, $\text{seed}=42$, sur nombre de commandes, montant moyen et quantité moyenne après `log1p` + `StandardScaler`, silhouette **0,4962**) avec exports CSV (`customer_segments.csv`, `segment_summary.csv`).
- Réception Structured Streaming sous Windows (Batch 0 et Batch 1 de 3 commandes chacun via configuration locale / JAR `hadoop-bare-naked-local-fs` 0.1.0).

### À vérifier / Planifié
- Reprise du checkpoint streaming après arrêt/redémarrage et persistance dédiée (`stream_orders` avec déduplication sur `order_id`).
- Sauvegarde des segments en base (`customer_segments`) et validation complète de l'interface Streamlit (filtres, vue détail client, statuts de revue humaine *À vérifier*, *Expliqué*, *À investiguer* et notes).
- Réseau clients-produits en Scala (GraphX / GraphFrames).
- Tests de bout en bout, rapport final et répétition de la démonstration.



Hiba jokhakh