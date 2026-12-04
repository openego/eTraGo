#!/bin/bash
set -o pipefail

# --------------------------------------------------------------
# Make sure Python imports THIS eTraGo checkout
# --------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$SCRIPT_DIR" || exit 1

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "Python executable:"
which python

echo
echo "Checking imported eTraGo files..."

python - <<'PY'
import etrago
import etrago.network
import etrago.execute.market_optimization as mo

print("etrago:")
print(etrago.__file__)

print("network:")
print(etrago.network.__file__)

print("market_optimization:")
print(mo.__file__)
PY

if [ $? -ne 0 ]; then
    echo "Failed to import eTraGo."
    exit 1
fi

CONFIG="$SCRIPT_DIR/args.json"

ZONES=(
     #"status_quo"
     #"DE2"
     "DE3"
     #"DE4"
     "DE5"
)

AC_CLUSTERS="100"
FOCUS_CLUSTERS="50"
SNAPSHOTS="168"

# Optional overrides from the command line, e.g.
#   RUN_ZONES="DE3" RUN_SNAPSHOTS=48 ./run_all_market_zones.sh
#   RUN_START=8017 RUN_SNAPSHOTS=8760 (= December; RUN_SNAPSHOTS is the last hour)
if [ -n "${RUN_ZONES:-}" ]; then
    read -ra ZONES <<< "$RUN_ZONES"
fi
SNAPSHOTS="${RUN_SNAPSHOTS:-$SNAPSHOTS}"
START_SNAPSHOT="${RUN_START:-1}"

# Transfer capacity between bidding zones in the market model
# LINE_LIMITS: "true"  = hourly limits of the underlying lines (branch
#                        capacity factor + dynamic line rating)
#              "false" = old eTraGo behaviour (sum of line ratings)
# CAPACITY_FACTOR: extra factor on links between two German zones
#              (1.0 = off, e.g. 0.7 = 70 % of the line limit tradable)
# LINE_LIMITS_SCOPE: links that get the line limits: "all", "german"
#              (at least one German zone) or "internal" (two German zones)
LINE_LIMITS="true"
LINE_LIMITS_SCOPE="${LINE_LIMITS_SCOPE:-german}"
CAPACITY_FACTOR="0.7"

# Links that keep their existing capacity in the market model (no
# market-driven build-out): "all", "german" (at least one German zone; links
# between two foreign zones may still be expanded), "internal" or "false"
FIX_INTERZONAL="${FIX_INTERZONAL:-german}"

# German borders (AC and DC) keep their existing capacity in the grid
# optimisation as well ("true"/"false"; run names get the tag "gridfix")
FIX_GRID_INTERZONAL="${FIX_GRID_INTERZONAL:-false}"
case "${FIX_GRID_INTERZONAL,,}" in
    true) FIX_GRID_INTERZONAL="true"; GRIDFIX_TAG="_gridfix" ;;
    false) FIX_GRID_INTERZONAL="false"; GRIDFIX_TAG="" ;;
    *) echo "ERROR: FIX_GRID_INTERZONAL must be true or false, found '$FIX_GRID_INTERZONAL'."; exit 1 ;;
esac

# Extra factor per neighbour on the market links of the German borders (AC):
# the market link sums all border lines, the grid model's first line is full
# long before. "true" = factors from the gridfix runs of 01./02.12.2026 (share
# of the line sum used when the first border line was full, median, DE3);
# "false" = off. Run names get the tag "bcf".
BORDER_FACTOR="${BORDER_FACTOR:-false}"
case "${BORDER_FACTOR,,}" in
    true) BORDER_FACTOR="true"; BCF_TAG="_bcf" ;;
    false) BORDER_FACTOR="false"; BCF_TAG="" ;;
    *) echo "ERROR: BORDER_FACTOR must be true or false, found '$BORDER_FACTOR'."; exit 1 ;;
esac

# H2_to_power, H2_to_CH4 and CH4_to_H2 keep the market investment in the
# grid optimisation ("false" = the grid stage decides them again)
FIX_H2_CONVERSION="${FIX_H2_CONVERSION:-true}"

# Electrolysers keep the market total per zone and H2 bus, the grid
# optimisation chooses the nodes ("false" = market locations are kept);
# H2-to-power and H2 stores move with them
# ELY_LOCATION_GROUP: "zone" or "zone_h2" (zone and H2 bus)
# ELY_LOCATION_MAX_SHARE: max. share of a group total per node (1.0 = off)
OPT_ELY_LOCATION="${OPT_ELY_LOCATION:-true}"
ELY_LOCATION_GROUP="${ELY_LOCATION_GROUP:-zone}"
ELY_LOCATION_MAX_SHARE="${ELY_LOCATION_MAX_SHARE:-0.25}"

# H2 network of the focus region (eGon2035 has no H2 transport)
# ELY_SITE_LIMIT: "data" (1 MW per site in eGon2035) or "egon_dev"
#              (120 MW at HV/MV, 5000 MW at EHV substations)
# CONNECT_FOCUS_H2: "false", "retrofit" (H2 links along the CH4 pipelines
#              touching the focus region) or "nearest" (new pipelines)
# CONNECT_FOCUS_CAVERNS: link focus salt caverns to the nearest focus H2 bus
# H2_RETROFIT_SHARE: max. H2 capacity as share of the CH4 pipeline capacity
# H2_RETROFIT_COST: annualised retrofit cost [EUR/MW/km/a]
ELY_SITE_LIMIT="${ELY_SITE_LIMIT:-egon_dev}"
CONNECT_FOCUS_H2="${CONNECT_FOCUS_H2:-retrofit}"
CONNECT_FOCUS_CAVERNS="${CONNECT_FOCUS_CAVERNS:-false}"
H2_RETROFIT_SHARE="${H2_RETROFIT_SHARE:-0.6}"
H2_RETROFIT_COST="${H2_RETROFIT_COST:-8.3}"

# Bidding-zone polygons for DE2-DE5
# ZONE_SHAPES: "Reconstructed" (default since 25.11.2026: reconstructed ACER
#              zones, zones numbered J1 = 1, ...; run names get the tag
#              "zrecon") or "Basic" (Zenodo record 14833526, used up to the
#              16.11.2026 round). Case-insensitive.
ZONE_SHAPES="${ZONE_SHAPES:-Reconstructed}"
case "${ZONE_SHAPES,,}" in
    basic) ZONE_SHAPES="Basic"; ZONE_TAG="" ;;
    reconstructed) ZONE_SHAPES="Reconstructed"; ZONE_TAG="_zrecon" ;;
    *) echo "ERROR: ZONE_SHAPES must be Basic or Reconstructed, found '$ZONE_SHAPES'."; exit 1 ;;
esac

# Preserve the original configuration
CONFIG_BACKUP="$(mktemp)"
cp "$CONFIG" "$CONFIG_BACKUP"

restore_config() {
    cp "$CONFIG_BACKUP" "$CONFIG"
    rm -f "$CONFIG_BACKUP"
    echo "Original args.json restored."
}

trap restore_config EXIT


for ZONE in "${ZONES[@]}"; do

    echo "=========================================="
    echo "Starting run for ${ZONE}"
    echo "=========================================="

    RUN_NAME="${ZONE}_ac${AC_CLUSTERS}_focus${FOCUS_CLUSTERS}_s${SNAPSHOTS}${ZONE_TAG}${GRIDFIX_TAG}${BCF_TAG}_$(date +%Y%m%d_%H%M%S)"
    RUN_DIR="results_${RUN_NAME}"

    if [ -e "$RUN_DIR" ]; then
        echo "Result directory already exists: $RUN_DIR"
        exit 1
    fi

    mkdir -p "$RUN_DIR"

    # Update the correct fields in args.json
    ZONE="$ZONE" \
    RUN_DIR="$RUN_DIR" \
    RUN_NAME="$RUN_NAME" \
    AC_CLUSTERS="$AC_CLUSTERS" \
    FOCUS_CLUSTERS="$FOCUS_CLUSTERS" \
    SNAPSHOTS="$SNAPSHOTS" \
    START_SNAPSHOT="$START_SNAPSHOT" \
    LINE_LIMITS="$LINE_LIMITS" \
    LINE_LIMITS_SCOPE="$LINE_LIMITS_SCOPE" \
    CAPACITY_FACTOR="$CAPACITY_FACTOR" \
    FIX_INTERZONAL="$FIX_INTERZONAL" \
    FIX_GRID_INTERZONAL="$FIX_GRID_INTERZONAL" \
    BORDER_FACTOR="$BORDER_FACTOR" \
    FIX_H2_CONVERSION="$FIX_H2_CONVERSION" \
    OPT_ELY_LOCATION="$OPT_ELY_LOCATION" \
    ELY_LOCATION_GROUP="$ELY_LOCATION_GROUP" \
    ELY_LOCATION_MAX_SHARE="$ELY_LOCATION_MAX_SHARE" \
    ELY_SITE_LIMIT="$ELY_SITE_LIMIT" \
    CONNECT_FOCUS_H2="$CONNECT_FOCUS_H2" \
    CONNECT_FOCUS_CAVERNS="$CONNECT_FOCUS_CAVERNS" \
    H2_RETROFIT_SHARE="$H2_RETROFIT_SHARE" \
    H2_RETROFIT_COST="$H2_RETROFIT_COST" \
    ZONE_SHAPES="$ZONE_SHAPES" \
    CONFIG="$CONFIG" \
    python - <<'PY'
import json
import os
from pathlib import Path

config_path = Path(os.environ["CONFIG"])

with config_path.open(encoding="utf-8") as handle:
    args = json.load(handle)

zone = os.environ["ZONE"]
run_dir = str(Path(os.environ["RUN_DIR"]).resolve())
run_name = os.environ["RUN_NAME"]

FOCUS_REGION = [
    "Flensburg",
    "Kiel",
    "Lübeck",
    "Neumünster",
    "Dithmarschen",
    "Herzogtum Lauenburg",
    "Nordfriesland",
    "Ostholstein",
    "Pinneberg",
    "Plön",
    "Rendsburg-Eckernförde",
    "Schleswig-Flensburg",
    "Segeberg",
    "Steinburg",
    "Stormarn",
]

market = args["method"]["market_optimization"]
clustering = args["network_clustering"]
cluster_method = clustering["method"]
electricity = clustering["electricity_grid"]

# Bidding-zone and temporal configuration
market["market_zones"] = zone
market["snapshot_step"] = 5

# Transfer capacity between bidding zones
line_limits = os.environ["LINE_LIMITS"].strip().lower()
if line_limits not in ("true", "false"):
    raise SystemExit(f"ERROR: LINE_LIMITS must be true or false, found {line_limits!r}.")
market["interzonal_line_limits"] = line_limits == "true"
line_limits_scope = os.environ["LINE_LIMITS_SCOPE"].strip().lower()
if line_limits_scope not in ("all", "german", "internal"):
    raise SystemExit(f"ERROR: LINE_LIMITS_SCOPE must be all, german or internal, found {line_limits_scope!r}.")
market["interzonal_line_limits_scope"] = line_limits_scope
try:
    capacity_factor = float(os.environ["CAPACITY_FACTOR"])
except ValueError:
    raise SystemExit("ERROR: CAPACITY_FACTOR must be a number.")
if not 0.0 < capacity_factor <= 1.0:
    raise SystemExit(f"ERROR: CAPACITY_FACTOR must be in (0, 1], found {capacity_factor}.")
market["interzonal_capacity_factor"] = capacity_factor

fix_interzonal = os.environ["FIX_INTERZONAL"].strip().lower()
if fix_interzonal not in ("all", "german", "internal", "false"):
    raise SystemExit(f"ERROR: FIX_INTERZONAL must be all, german, internal or false, found {fix_interzonal!r}.")
market["fix_interzonal_capacity_in_market"] = False if fix_interzonal == "false" else fix_interzonal

fix_grid_interzonal = os.environ["FIX_GRID_INTERZONAL"].strip().lower()
if fix_grid_interzonal not in ("true", "false"):
    raise SystemExit(f"ERROR: FIX_GRID_INTERZONAL must be true or false, found {fix_grid_interzonal!r}.")
market["fix_interzonal_capacity_in_grid"] = fix_grid_interzonal == "true"

border_factor = os.environ["BORDER_FACTOR"].strip().lower()
if border_factor not in ("true", "false"):
    raise SystemExit(f"ERROR: BORDER_FACTOR must be true or false, found {border_factor!r}.")
# Share of the border line sum usable when the first border line was full
# (gridfix runs 01./02.12.2026, DE3, median; status_quo almost the same).
# CH (never congested) and BE (one line) keep factor 1.
market["border_capacity_factor"] = (
    {"NL": 0.37, "AT": 0.53, "FR": 0.67, "DK": 0.73, "CZ": 0.77, "PL": 0.83}
    if border_factor == "true" else False
)

fix_conversion = os.environ["FIX_H2_CONVERSION"].strip().lower()
if fix_conversion not in ("true", "false"):
    raise SystemExit(f"ERROR: FIX_H2_CONVERSION must be true or false, found {fix_conversion!r}.")
market["fix_h2_conversion_investments_in_grid"] = fix_conversion == "true"

opt_ely_location = os.environ["OPT_ELY_LOCATION"].strip().lower()
if opt_ely_location not in ("true", "false"):
    raise SystemExit(f"ERROR: OPT_ELY_LOCATION must be true or false, found {opt_ely_location!r}.")
market["optimize_electrolyzer_location_in_grid"] = opt_ely_location == "true"
ely_group = os.environ["ELY_LOCATION_GROUP"].strip().lower()
if ely_group not in ("zone", "zone_h2"):
    raise SystemExit(f"ERROR: ELY_LOCATION_GROUP must be zone or zone_h2, found {ely_group!r}.")
market["electrolyzer_location_group"] = ely_group
try:
    max_share = float(os.environ["ELY_LOCATION_MAX_SHARE"])
except ValueError:
    raise SystemExit("ERROR: ELY_LOCATION_MAX_SHARE must be a number.")
if not 0.0 < max_share <= 1.0:
    raise SystemExit(f"ERROR: ELY_LOCATION_MAX_SHARE must be in (0, 1], found {max_share}.")
market["electrolyzer_location_max_share"] = max_share

site_limit = os.environ["ELY_SITE_LIMIT"].strip().lower()
if site_limit not in ("data", "egon_dev"):
    raise SystemExit(f"ERROR: ELY_SITE_LIMIT must be data or egon_dev, found {site_limit!r}.")
market["electrolyzer_site_limit"] = site_limit
connect_h2 = os.environ["CONNECT_FOCUS_H2"].strip().lower()
if connect_h2 not in ("false", "retrofit", "nearest"):
    raise SystemExit(f"ERROR: CONNECT_FOCUS_H2 must be false, retrofit or nearest, found {connect_h2!r}.")
market["connect_focus_h2"] = False if connect_h2 == "false" else connect_h2
connect_caverns = os.environ["CONNECT_FOCUS_CAVERNS"].strip().lower()
if connect_caverns not in ("true", "false"):
    raise SystemExit(f"ERROR: CONNECT_FOCUS_CAVERNS must be true or false, found {connect_caverns!r}.")
market["connect_focus_saltcaverns"] = connect_caverns == "true"
try:
    retrofit_share = float(os.environ["H2_RETROFIT_SHARE"])
    retrofit_cost = float(os.environ["H2_RETROFIT_COST"])
except ValueError:
    raise SystemExit("ERROR: H2_RETROFIT_SHARE and H2_RETROFIT_COST must be numbers.")
if not 0.0 < retrofit_share <= 1.0 or retrofit_cost < 0.0:
    raise SystemExit("ERROR: H2_RETROFIT_SHARE must be in (0, 1] and H2_RETROFIT_COST >= 0.")
market["h2_retrofit_capacity_share"] = retrofit_share
market["h2_retrofit_capital_cost"] = retrofit_cost

zone_shapes = os.environ["ZONE_SHAPES"].strip()
if zone_shapes not in ("Basic", "Reconstructed"):
    raise SystemExit(f"ERROR: ZONE_SHAPES must be Basic or Reconstructed, found {zone_shapes!r}.")
market["market_zone_shapes"] = zone_shapes

args["start_snapshot"] = int(os.environ["START_SNAPSHOT"])
args["end_snapshot"] = int(os.environ["SNAPSHOTS"])
args["skip_snapshots"] = 5

# Focus-region configuration
cluster_method["focus_region"] = FOCUS_REGION
focus_clusters = int(os.environ["FOCUS_CLUSTERS"])

electricity["cluster_within_focus"] = True
electricity["n_clusters_focus"] = focus_clusters
electricity["n_clusters"] = int(os.environ["AC_CLUSTERS"])
if "gas_grids" in clustering:
    clustering["gas_grids"]["cluster_within_focus"] = False

# Required for ordinary and negative load shedding
args["load_shedding"] = True

# Separate output directory
args["export_results_path"] = run_dir

# Validate production solver configuration
solver_options = args.setdefault("solver_options", {})

required_solver_options = {
    "method": 2,
    "threads": 4,
    "NumericFocus": 3,
    "ScaleFlag": 2,
    "BarHomogeneous": 1,
}

for key, expected in required_solver_options.items():
    actual = solver_options.get(key)

    if actual != expected:
        raise SystemExit(
            f"ERROR: solver option {key!r} must be {expected!r}, "
            f"found {actual!r}."
        )

# Separate solver log
solver_log = str(Path(run_dir) / f"solver_{run_name}.log")

if "logFile" in solver_options:
    solver_options["logFile"] = solver_log
else:
    solver_options["LogFile"] = solver_log

# Validate the effective configuration
focus_region = cluster_method.get("focus_region")
cluster_within_focus = electricity.get("cluster_within_focus")
n_clusters_focus = electricity.get("n_clusters_focus")

if len(focus_region or []) != 15:
    raise SystemExit(
        f"ERROR: expected 15 focus districts, found {len(focus_region or [])}."
    )

if cluster_within_focus is not True:
    raise SystemExit(
        "ERROR: cluster_within_focus must be True."
    )

if n_clusters_focus != focus_clusters:
    raise SystemExit(
        "ERROR: n_clusters_focus does not match "
        f"FOCUS_CLUSTERS={focus_clusters}."
    )

if not 1 <= focus_clusters < electricity["n_clusters"]:
    raise SystemExit(
        "ERROR: FOCUS_CLUSTERS must be between 1 and "
        "AC_CLUSTERS - 1."
    )

if args.get("load_shedding") is not True:
    raise SystemExit(
        "ERROR: load_shedding must be True."
    )

if Path(args["export_results_path"]).resolve() != Path(run_dir).resolve():
    raise SystemExit(
        "ERROR: export_results_path does not match RUN_DIR."
    )
# Write the effective configuration
with config_path.open("w", encoding="utf-8") as handle:
    json.dump(args, handle, indent=4, ensure_ascii=False)
    handle.write("\n")

print("Effective settings:")
print("  market_zones:", market["market_zones"])
print("  market_zone_shapes:", market["market_zone_shapes"])
print("  total AC clusters:", electricity["n_clusters"])
print("  focus AC clusters:", n_clusters_focus)
print("  snapshots:", args["start_snapshot"], "-", args["end_snapshot"])
print("  snapshot_step:", market["snapshot_step"])
print("  interzonal_line_limits:", market["interzonal_line_limits"])
print("  interzonal_line_limits_scope:", market["interzonal_line_limits_scope"])
print("  interzonal_capacity_factor:", market["interzonal_capacity_factor"])
print("  fix_interzonal_capacity_in_market:", market["fix_interzonal_capacity_in_market"])
print("  fix_interzonal_capacity_in_grid:", market["fix_interzonal_capacity_in_grid"])
print("  border_capacity_factor:", market["border_capacity_factor"])
print("  fix_h2_conversion_investments_in_grid:", market["fix_h2_conversion_investments_in_grid"])
print("  optimize_electrolyzer_location_in_grid:", market["optimize_electrolyzer_location_in_grid"])
print("  electrolyzer_location_group:", market["electrolyzer_location_group"])
print("  electrolyzer_location_max_share:", market["electrolyzer_location_max_share"])
print("  electrolyzer_site_limit:", market["electrolyzer_site_limit"])
print("  connect_focus_h2:", market["connect_focus_h2"])
print("  connect_focus_saltcaverns:", market["connect_focus_saltcaverns"])
print("  h2_retrofit_capacity_share:", market["h2_retrofit_capacity_share"])
print("  h2_retrofit_capital_cost:", market["h2_retrofit_capital_cost"])
print("  skip_snapshots:", args["skip_snapshots"])
print("  focus districts:", len(focus_region))
print("  cluster_within_focus:", cluster_within_focus)
print("  load_shedding:", args["load_shedding"])
print("  solver:", args["solver"])
print("  solver options:")

for key, value in args["solver_options"].items():
    print(f"    {key}: {value}")

print("  results:", args["export_results_path"])
PY


    CONFIG_EDIT_EXIT_CODE=$?

    if [ "$CONFIG_EDIT_EXIT_CODE" -ne 0 ]; then
        echo "ERROR: failed to prepare the effective args.json."
        echo "The eTraGo run will not be started."
        exit "$CONFIG_EDIT_EXIT_CODE"
    fi

    cp "$CONFIG" "$RUN_DIR/args_input.json"

    echo "Running ${ZONE}..."

    ETRAGO_CONFIG="$CONFIG" \
    python -u appl.py 2>&1 | tee "${RUN_DIR}/${RUN_NAME}.log"

    EXIT_CODE=${PIPESTATUS[0]}

    if [ "$EXIT_CODE" -ne 0 ]; then
        echo "Run ${ZONE} failed with exit code ${EXIT_CODE}."
        echo "Stopping loop."
        exit "$EXIT_CODE"
    fi

    REQUIRED_STAGES=(
        "original_network_topology"
        "pre_market_optimization"
        "market_optimization"
        "grid_optimization"
    )

    for STAGE in "${REQUIRED_STAGES[@]}"; do
        REQUIRED_FILE="${RUN_DIR}/${STAGE}/buses.csv"

        if [ ! -f "$REQUIRED_FILE" ]; then
            echo "ERROR: expected export is missing:"
            echo "  $REQUIRED_FILE"
            echo "Stopping batch."
            exit 1
        fi
    done

    echo "All required network exports verified."


    echo "Finished ${ZONE}"
    echo "Results: ${RUN_DIR}"
    echo "Log: ${RUN_DIR}/${RUN_NAME}.log"

done

echo "All five runs finished."