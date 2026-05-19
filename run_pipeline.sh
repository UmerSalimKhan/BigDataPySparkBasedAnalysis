#!/bin/bash
# ============================================================
#  Supply Chain Big Data Pipeline — Full Automation Script
#  Executes all components in order without intervention
# ============================================================

set -e  # Exit immediately on any error

# ── Colour helpers ───────────────────────────────────────────
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log()  { echo -e "${GREEN}[PIPELINE]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARNING]${NC}  $1"; }
fail() { echo -e "${RED}[ERROR]${NC}    $1"; exit 1; }

# ── Configuration — edit these paths before running ─────────
DATA_ROOT="${DATA_ROOT:-/DRIVE_BLOB_DISS/Data}"
SQL_ROOT="${SQL_ROOT:-/DRIVE_BLOB_DISS/processed_data_sql}"
TABLEAU_ROOT="${TABLEAU_ROOT:-/DRIVE_BLOB_DISS/tableau_data}"
SUPPLY_CSV="DataCoSupplyChainDataset.csv"
LOGS_CSV="tokenized_access_logs.csv"
PYTHON_SCRIPT="pipeline.py"
LOG_FILE="pipeline_run_$(date +%Y%m%d_%H%M%S).log"

# ── Step 0 · Preflight checks ────────────────────────────────
log "Step 0 — Preflight checks"

command -v python3 >/dev/null 2>&1 || fail "python3 not found. Please install Python 3."
command -v pip    >/dev/null 2>&1 || fail "pip not found."

if [ ! -d "$DATA_ROOT" ]; then
    fail "DATA_ROOT not found: $DATA_ROOT\nSet the DATA_ROOT env variable to your data folder."
fi
if [ ! -f "$DATA_ROOT/$SUPPLY_CSV" ]; then
    fail "Supply chain dataset not found: $DATA_ROOT/$SUPPLY_CSV"
fi
if [ ! -f "$DATA_ROOT/$LOGS_CSV" ]; then
    fail "Access logs dataset not found: $DATA_ROOT/$LOGS_CSV"
fi

mkdir -p "$SQL_ROOT" "$TABLEAU_ROOT"
log "Output directories ready."

# ── Step 1 · Install dependencies ───────────────────────────
log "Step 1 — Installing / verifying Python dependencies"
pip install pyspark matplotlib seaborn --quiet \
    && log "Dependencies OK." \
    || fail "Dependency installation failed."

# ── Step 2 · Generate the Python pipeline script ────────────
log "Step 2 — Writing pipeline.py"

cat > "$PYTHON_SCRIPT" << 'PYEOF'
"""
Supply Chain Big Data — Automated Analysis Pipeline
Covers all three research questions and persists results to SQLite + CSV.
"""

import sys
import sqlite3
import os

# ── Spark setup ──────────────────────────────────────────────
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, when
import pyspark.sql.functions as F
import matplotlib
matplotlib.use("Agg")          # headless — no display needed
import matplotlib.pyplot as plt
import seaborn as sns

DATA_ROOT    = os.environ["DATA_ROOT"]
SQL_ROOT     = os.environ["SQL_ROOT"]
TABLEAU_ROOT = os.environ["TABLEAU_ROOT"]
SUPPLY_CSV   = os.path.join(DATA_ROOT, "DataCoSupplyChainDataset.csv")
LOGS_CSV     = os.path.join(DATA_ROOT, "tokenized_access_logs.csv")

print(">>> Initialising Spark session …")
spark = (
    SparkSession.builder
    .appName("SupplyChainBigData")
    .config("spark.ui.showConsoleProgress", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# ── Data loading ─────────────────────────────────────────────
print(">>> Loading datasets …")
df_supply = spark.read.csv(SUPPLY_CSV, header=True, inferSchema=False)
df_logs   = spark.read.csv(LOGS_CSV,   header=True, inferSchema=False)
print(f"    Supply chain rows : {df_supply.count():,}")
print(f"    Access log rows   : {df_logs.count():,}")

# ════════════════════════════════════════════════════════════
# RQ1 — Delivery Delay Analysis
# ════════════════════════════════════════════════════════════
print("\n>>> RQ1 — Delivery Delay Analysis …")

df1 = (
    df_supply
    .filter(
        col("Days for shipment (scheduled)").isNotNull() &
        col("Days for shipping (real)").isNotNull()
    )
    .withColumn("scheduled", col("Days for shipment (scheduled)").cast("double"))
    .withColumn("actual",    col("Days for shipping (real)").cast("double"))
    .withColumn("delay",     col("scheduled") - col("actual"))
    .withColumn(
        "delay_status",
        when(col("delay") > 0, "Late")
        .when(col("delay") < 0, "Early")
        .otherwise("On Time")
    )
)

delay_analysis = (
    df1.groupBy("Category Name")
       .agg(avg("delay").alias("avg_delay"))
)
print("    Average delay per category:")
delay_analysis.show(truncate=False)

delay_status_counts = (
    df1.groupBy("delay_status").count()
       .withColumnRenamed("count", "total")
)
print("    Delay status distribution:")
delay_status_counts.show()

# Plot — delay status pie chart
status_pd = delay_status_counts.toPandas()
plt.figure(figsize=(6, 6))
plt.pie(status_pd["total"], labels=status_pd["delay_status"], autopct="%1.1f%%")
plt.title("Delivery Delay Status Distribution")
plt.tight_layout()
plt.savefig(os.path.join(TABLEAU_ROOT, "rq1_delay_status.png"))
plt.close()

# Plot — average delay per category bar chart
delay_pd = delay_analysis.toPandas().sort_values("avg_delay")
plt.figure(figsize=(12, 6))
plt.barh(delay_pd["Category Name"], delay_pd["avg_delay"], color="steelblue")
plt.xlabel("Average Delay (days)")
plt.title("RQ1 — Average Delivery Delay by Category")
plt.tight_layout()
plt.savefig(os.path.join(TABLEAU_ROOT, "rq1_delay_by_category.png"))
plt.close()
print("    RQ1 plots saved.")

# ════════════════════════════════════════════════════════════
# RQ2 — Bottleneck Detection
# ════════════════════════════════════════════════════════════
print("\n>>> RQ2 — Bottleneck Detection …")

df2 = df_supply.select("Shipping Mode", "Order Status").dropna()
bottleneck = df2.groupBy("Shipping Mode", "Order Status").count()
print("    Bottleneck sample (top 10):")
bottleneck.orderBy(col("count").desc()).show(10)

# Plot — pivot bar chart
bt_pd = bottleneck.toPandas()
pivot_df = bt_pd.pivot(index="Shipping Mode", columns="Order Status", values="count")
pivot_df.plot(kind="bar", figsize=(12, 6))
plt.title("RQ2 — Bottleneck by Shipping Mode and Order Status")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(TABLEAU_ROOT, "rq2_bottleneck.png"))
plt.close()

# Seaborn version
plt.figure(figsize=(12, 6))
sns.barplot(data=bt_pd, x="Shipping Mode", y="count", hue="Order Status")
plt.title("RQ2 — Bottleneck Analysis (Seaborn)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(TABLEAU_ROOT, "rq2_bottleneck_seaborn.png"))
plt.close()
print("    RQ2 plots saved.")

# ════════════════════════════════════════════════════════════
# RQ3 — Web Traffic and Demand Correlation
# ════════════════════════════════════════════════════════════
print("\n>>> RQ3 — Web Traffic and Demand Analysis …")

traffic = (
    df_logs
    .dropna(subset=["Category"])
    .groupBy("Category").count()
    .withColumnRenamed("count", "traffic")
    .withColumn("Category", F.lower(F.col("Category")))
)

demand = (
    df_supply
    .groupBy("Category Name").count()
    .withColumnRenamed("count", "demand")
    .withColumn("Category Name", F.lower(F.col("Category Name")))
)

combined = traffic.join(
    demand,
    traffic["Category"] == demand["Category Name"],
    "inner"
)
print("    Combined traffic + demand (top 20):")
combined.select("Category", "traffic", "demand").show(20)

correlation = combined.stat.corr("traffic", "demand")
print(f"\n    Pearson correlation (traffic vs demand): {correlation:.4f}")
if abs(correlation) >= 0.7:
    print("    Interpretation: Strong positive correlation.")
elif abs(correlation) >= 0.4:
    print("    Interpretation: Moderate correlation.")
else:
    print("    Interpretation: Weak correlation.")

# Plot — traffic vs demand bar chart
comb_pd = combined.toPandas().sort_values("demand", ascending=False)
comb_pd.plot(kind="bar", x="Category", y=["traffic", "demand"], figsize=(14, 6))
plt.title("RQ3 — Traffic and Demand Analysis")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(os.path.join(TABLEAU_ROOT, "rq3_traffic_demand.png"))
plt.close()

# Scatter — correlation visualisation
plt.figure(figsize=(8, 6))
plt.scatter(comb_pd["traffic"], comb_pd["demand"], alpha=0.6, color="darkorange")
plt.xlabel("Web Traffic")
plt.ylabel("Order Demand")
plt.title(f"RQ3 — Traffic vs Demand (r = {correlation:.3f})")
plt.tight_layout()
plt.savefig(os.path.join(TABLEAU_ROOT, "rq3_correlation_scatter.png"))
plt.close()
print("    RQ3 plots saved.")

# ════════════════════════════════════════════════════════════
# Persist results — SQLite + CSV
# ════════════════════════════════════════════════════════════
print("\n>>> Persisting results to SQLite …")
db_path = os.path.join(SQL_ROOT, "supplychain.db")
conn = sqlite3.connect(db_path)

delay_analysis.toPandas().to_sql("delay",      conn, if_exists="replace", index=False)
bottleneck.toPandas().to_sql("bottleneck",      conn, if_exists="replace", index=False)
traffic.toPandas().to_sql("traffic",            conn, if_exists="replace", index=False)
delay_status_counts.toPandas().to_sql("delay_status", conn, if_exists="replace", index=False)
combined.select("Category", "traffic", "demand").toPandas().to_sql(
    "traffic_demand_combined", conn, if_exists="replace", index=False
)

conn.commit()
conn.close()
print(f"    SQLite database saved → {db_path}")

print("\n>>> Exporting CSV files for Tableau …")
delay_analysis.toPandas().to_csv(os.path.join(TABLEAU_ROOT, "delay.csv"),      index=False)
bottleneck.toPandas().to_csv(os.path.join(TABLEAU_ROOT, "bottleneck.csv"),      index=False)
traffic.toPandas().to_csv(os.path.join(TABLEAU_ROOT, "traffic.csv"),            index=False)
combined.select("Category", "traffic", "demand").toPandas().to_csv(
    os.path.join(TABLEAU_ROOT, "traffic_demand_combined.csv"), index=False
)
print(f"    CSVs saved → {TABLEAU_ROOT}")

print("\n>>> Pipeline complete. All results persisted successfully.")
spark.stop()
PYEOF

log "pipeline.py written."

# ── Step 3 · Execute the pipeline ───────────────────────────
log "Step 3 — Executing pipeline (logging to $LOG_FILE)"

export DATA_ROOT SQL_ROOT TABLEAU_ROOT

python3 "$PYTHON_SCRIPT" 2>&1 | tee "$LOG_FILE"
PIPELINE_EXIT=${PIPESTATUS[0]}

if [ "$PIPELINE_EXIT" -ne 0 ]; then
    fail "Pipeline exited with code $PIPELINE_EXIT. Check $LOG_FILE for details."
fi

# ── Step 4 · Verify outputs ──────────────────────────────────
log "Step 4 — Verifying outputs"

EXPECTED_CSVS=(
    "delay.csv"
    "bottleneck.csv"
    "traffic.csv"
    "traffic_demand_combined.csv"
)
EXPECTED_PLOTS=(
    "rq1_delay_status.png"
    "rq1_delay_by_category.png"
    "rq2_bottleneck.png"
    "rq2_bottleneck_seaborn.png"
    "rq3_traffic_demand.png"
    "rq3_correlation_scatter.png"
)

ALL_OK=true
for f in "${EXPECTED_CSVS[@]}"; do
    [ -f "$TABLEAU_ROOT/$f" ] \
        && log "  ✓  $f" \
        || { warn "  ✗  MISSING: $f"; ALL_OK=false; }
done
for f in "${EXPECTED_PLOTS[@]}"; do
    [ -f "$TABLEAU_ROOT/$f" ] \
        && log "  ✓  $f" \
        || { warn "  ✗  MISSING: $f"; ALL_OK=false; }
done
[ -f "$SQL_ROOT/supplychain.db" ] \
    && log "  ✓  supplychain.db" \
    || { warn "  ✗  MISSING: supplychain.db"; ALL_OK=false; }

# ── Summary ──────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════"
if $ALL_OK; then
    log "ALL STEPS COMPLETED SUCCESSFULLY"
else
    warn "Pipeline finished with missing outputs — review $LOG_FILE"
fi
echo "  Log file  : $LOG_FILE"
echo "  SQLite DB : $SQL_ROOT/supplychain.db"
echo "  CSVs      : $TABLEAU_ROOT/"
echo "═══════════════════════════════════════════════"
