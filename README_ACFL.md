# ACFL — Adversarially-Conditioned Federated Learning

Poisoning-resilient FL defense for the
[I-Fusion/drift-fairroad](https://github.com/I-Fusion/drift-fairroad)
evaluation testbed (IEEE AESS Challenge 3), plus the harness needed to
**reproduce the main results**.

This tree is meant to live at the **root of `drift-fairroad`** (alongside
`fl-time-series/`, `data/`, and `docker/`).

## What this adds

| Path | Role |
|------|------|
| `acfl/` | Defense package (Layers 1–3) + robust baselines |
| `run_acfl_system.py` | End-to-end FL runner (`acfl.acfl_server`) |
| `benchmarks/` | Main results / ablation / Layer‑3 harnesses |
| `scripts/` | Dataset collection, eval helpers, MP demos, table sync |
| `fl-time-series/models/tiny_packet_cnn.py` | Drone-scale TinyPacketCNN (~14k params) |
| `fl-time-series/config_classification_drone.py` | Packet FL profile that selects TinyPacketCNN |
| `fl-time-series/checkpoints/acfl_examples/` | Example ACFL / FedAvg `.pt` (Byzantine, seed 42) |
| `fl-time-series/checkpoints/acfl_probes_sitl.pt` | Layer‑1 / Layer‑3 probe set |
| `fl-time-series/checkpoints/acfl_journal_seed42/` | Seed‑42 journal servers (3 attacks × 5 defenders) |
| `tests/` | Unit tests for the ACFL package |
| `requirements-acfl.txt` | Extra Python deps beyond `requirements.txt` |

Useful scripts (under `scripts/`):

| Script | Role |
|--------|------|
| `collect_sitl_dataset.sh` / `collect_validate_missions.sh` / `collect_drone_missions.sh` | SITL collection |
| `build_agent_mission_dataset.py` | Agent–mission FL packet layout |
| `generate_probe_set.py` | Layer‑1 counterfactual probes |
| `evaluate_acfl.py` / `evaluate_layer3_sitl.py` | Trust-score / Layer‑3 helpers |
| `run_acfl_mp_sitl_demo.py` / `pack_acfl_mp_demo.py` | Mission Planner fly / pack |

### Defense layers

1. **Layer 1 — Counterfactual update validation**  
   Subspace / round-consistency checks plus attack-probe harm scoring
   before aggregation.
2. **Layer 2 — Trust-weighted aggregation**  
   Byzantine-tolerant mix of robust statistics and cyber-physical trust.
3. **Layer 3 — Spoofing countermeasures**  
   Hardened global model for waypoint injection / GNSS spoof detection.

## Install

Until the ACFL PR is merged, clone the **`acfl-deliverable`** branch (not `v2`).

**Linux / macOS**

```bash
git clone -b acfl-deliverable https://github.com/I-Fusion/drift-fairroad.git
cd drift-fairroad

python3 -m venv fl_env
source fl_env/bin/activate
pip install -r requirements.txt
pip install -r requirements-acfl.txt
```

**Windows (PowerShell)**

```powershell
git clone -b acfl-deliverable https://github.com/I-Fusion/drift-fairroad.git
cd drift-fairroad

python -m venv fl_env
fl_env\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-acfl.txt
```

If script activation is blocked, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## Quick start (stock example packets)

**Linux / macOS**

```bash
python run_acfl_system.py \
    --data-dir data/train/packets \
    --config config_classification_drone \
    --learning-mode classification \
    --num-clients 3 --min-clients 2 --max-fl-rounds 12
```

**Windows (PowerShell)** — same args; use `` ` `` for line continuation if you split lines:

```powershell
python run_acfl_system.py `
  --data-dir data/train/packets `
  --config config_classification_drone `
  --learning-mode classification `
  --num-clients 3 --min-clients 2 --max-fl-rounds 12
```

## Reproduce main results

Raw SITL flight data is **not** shipped in git (large artifacts). Get the
dataset from Google Drive or regenerate it locally, then run the benchmark to
produce checkpoints and result JSONs. The FL matrix (3 attacks × 5 defenders ×
10 seeds × 12 rounds) is long — start with a smoke subset if needed.

### Dataset

**Option A — download** (SITL / FL packet data only):

[Google Drive folder](https://drive.google.com/drive/folders/1hMjufuT59FY8nTBZa711rrNGvbukMK4S?usp=sharing)

Unpack under the repo so paths look like:

| Path | Contents |
|------|----------|
| `data/sitl_dataset/` | Primary SITL runs + `fl/packets/` agent–mission layout |
| `data/sitl_validate/` | Validate batch runs (if present in the pack) |
| `data/sitl_drone_extra/` | Supplemental drone missions (if present) |

Full 10‑seed `evaluation_results/` trees are **not** on Drive (regenerate with
the main results / ablation harnesses below). The repo **does** ship a small
curated checkpoint pack (~1.4 MB) under `fl-time-series/checkpoints/`:

| Path | Contents |
|------|----------|
| `acfl_examples/byzantine_seed42_{fedavg,acfl_full}.pt` | MP demo / smoke detectors |
| `acfl_probes_sitl.pt` | Probe set for Layer‑3 / SpoofingDetector |
| `acfl_journal_seed42/journal_*_seed42_*/server_checkpoint.pt` | Seed‑42 main matrix (15 servers) |

Layer‑3-only reuse of the seed‑42 pack (no FL retrain):

```bash
# Linux / macOS / WSL
python3 benchmarks/run_drone_combined_layer3_benchmark.py --layer3-only \
  --checkpoint-root fl-time-series/checkpoints/acfl_journal_seed42 \
  --seeds 42
```

```powershell
# Windows PowerShell
python benchmarks/run_drone_combined_layer3_benchmark.py --layer3-only `
  --checkpoint-root fl-time-series/checkpoints/acfl_journal_seed42 `
  --seeds 42
```

**Option B — generate** with the collection scripts below (needs ArduPilot SITL;
wall-clock is hours).

### 1. One-time ArduPilot SITL setup (Option B only)

SITL collection scripts are Bash-oriented. On Windows, use **WSL2** or
**Git Bash** for this section (ArduPilot SITL is also simplest under Linux/WSL).

**Linux / macOS / WSL**

```bash
bash simulations/setup_sitl.sh
export ARDUPILOT_DIR=$HOME/ardupilot
```

**Windows (PowerShell, after SITL exists under WSL or a local build)**

```powershell
$env:ARDUPILOT_DIR = "$env:USERPROFILE\ardupilot"   # or your WSL path via \\wsl$
```

See `simulations/SIMULATION_HARNESS.md` for ports, labeling, and debugging.

### 2. Collect the 20-mission paper dataset (Option B)

Matches the recorded primary recipe (seed **11**, **10** drones, winds
`{0,6,10}`, attacks `waypoint` / `gps` / `none`, 15× speedup, 300 m radius),
then adds validate (+4) and drone-extra (+6) missions.

**Linux / macOS / WSL**

```bash
bash scripts/collect_sitl_dataset.sh          # → data/sitl_dataset/
bash scripts/collect_validate_missions.sh     # → data/sitl_validate/
bash scripts/collect_drone_missions.sh        # → data/sitl_drone_extra/

python3 scripts/build_agent_mission_dataset.py \
  --train-runs data/sitl_dataset/runs \
  --extra-runs data/sitl_validate/runs \
  --extra-runs data/sitl_drone_extra/runs \
  --output data/sitl_dataset/fl/packets \
  --num-agents 10 --clean
```

**Windows (PowerShell)** — run the `bash scripts/collect_*.sh` steps in WSL/Git Bash,
then build packets with:

```powershell
python scripts/build_agent_mission_dataset.py `
  --train-runs data/sitl_dataset/runs `
  --extra-runs data/sitl_validate/runs `
  --extra-runs data/sitl_drone_extra/runs `
  --output data/sitl_dataset/fl/packets `
  --num-agents 10 --clean
```

Expected layout: `data/sitl_dataset/fl/packets/agent_XXX/mission_*.csv`
(~98k labeled packets across 10 agents × 2 missions).

Optional dataset stats (JSON; optional `--latex-out` path of your choice):

```bash
# Linux / macOS / WSL
python3 scripts/compute_dataset_statistics.py
```

```powershell
# Windows PowerShell
python scripts/compute_dataset_statistics.py
```

### 3. Layer‑1 probe set

The harness builds probes automatically when missing. To build them
yourself (pick any labeled mission CSV under the agent layout):

**Linux / macOS / WSL**

```bash
python3 scripts/generate_probe_set.py --mode classification \
  --packet-file data/sitl_dataset/fl/packets/agent_000/mission_drone_000.csv \
  --output fl-time-series/checkpoints/acfl_probes_sitl.pt
```

**Windows (PowerShell)**

```powershell
python scripts/generate_probe_set.py --mode classification `
  --packet-file data/sitl_dataset/fl/packets/agent_000/mission_drone_000.csv `
  --output fl-time-series/checkpoints/acfl_probes_sitl.pt
```

### 4. Main benchmark matrix

Defenders: FedAvg, coordinate median, trimmed mean, Krum, ACFL (full).  
Attacks: gradient scaling (10×), Byzantine, backdoor (35% poison / 5×).  
Seeds: 42–51. Config: `config_classification_drone` (TinyPacketCNN), 3 clients / quorum 2, 12 rounds.

**Linux / macOS / WSL**

```bash
# Full matrix (run from repo root)
python3 benchmarks/run_drone_journal_benchmark.py --seeds 42,43,44,45,46,47,48,49,50,51

# Smoke (3 seeds)
python3 benchmarks/run_drone_journal_benchmark.py --seeds 42,43,44
```

**Windows (PowerShell)**

```powershell
python benchmarks/run_drone_journal_benchmark.py --seeds 42,43,44,45,46,47,48,49,50,51
python benchmarks/run_drone_journal_benchmark.py --seeds 42,43,44
```

Outputs:

- `evaluation_results/acfl_tuning/drone_journal_benchmark.csv`
- `evaluation_results/acfl_tuning/drone_journal_benchmark.json`
- `evaluation_results/acfl_tuning/drone_journal_benchmark_summary.json`
- Per-scenario checkpoints under `evaluation_results/comprehensive_validation/journal_*`

## Mission Planner demos (FedAvg vs ACFL)

**Recorded video demos** (FedAvg vs ACFL scenes):  
[Google Drive — video demos](https://drive.google.com/drive/folders/12X_TecYLx8bBudwaCQdwtISi953Y6hMz?usp=drive_link)

Fly separate controller logs per scene so Mission Planner can show **EKF
(sysid 1/2/3)** vs **SIM truth (sysid 11/12/13)**. Generated packs land under
`results/demo_mission_planner/` (gitignored — regenerate locally).

### Prerequisites

**Linux / macOS / WSL**

```bash
bash simulations/setup_sitl.sh
export ARDUPILOT_DIR=$HOME/ardupilot
# Detectors: prefers checkpoints if you have run the FL matrix;
# otherwise falls back to fl-time-series/checkpoints/acfl_examples/*.pt
```

**Windows** — fly SITL from WSL if possible; Mission Planner itself is
native Windows (see play steps below). In PowerShell:

```powershell
$env:ARDUPILOT_DIR = "$env:USERPROFILE\ardupilot"
```

### Fly and pack

**Linux / macOS / WSL**

```bash
# All scenes × both controllers (fedavg, acfl)
python3 scripts/run_acfl_mp_sitl_demo.py --scene all

# One scene / one controller
python3 scripts/run_acfl_mp_sitl_demo.py --scene scene_a_gps_spoof --controller acfl

# Merge tlogs (dual sysids + NAMED_VALUE_FLOAT metrics) and pack for MP
python3 scripts/pack_acfl_mp_demo.py
```

**Windows (PowerShell)** — same entry points (`python` instead of `python3`):

```powershell
python scripts/run_acfl_mp_sitl_demo.py --scene all
python scripts/run_acfl_mp_sitl_demo.py --scene scene_a_gps_spoof --controller acfl
python scripts/pack_acfl_mp_demo.py
```

### Recommended play order

For each scene, open the **fedavg** tlog first, then the **acfl** tlog (same
map setup) so miss→break vs recover-on-detect is obvious:

1. `scene_c_clean` — baseline; EKF ≈ SIM
2. `scene_a_gps_spoof` — multi-wave GPS
3. `scene_b_waypoint_collude` — waypoint + GPS
4. `scene_d_fleet_collapse` — all-3 spoof
5. `scene_e_reference_uav` — 2-of-3 spoof; clean craft stays locked

Packed files live at:

```text
results/demo_mission_planner/mission_planner/<scene>/{fedavg,acfl}/
  multivehicle_sync.tlog   # play this
  mission.waypoints        # load for map overlay
  README.md                # per-run notes
```

### Play telemetry logs in Mission Planner

Use a recent [Mission Planner](https://ardupilot.org/planner/) build (Windows
is the usual path; Mono/Linux builds work if tlog replay is available).

1. **Load waypoints (optional but recommended)**  
   Open **Flight Plan → Load WP** and select `mission.waypoints` from the same
   folder as the tlog. Mission Planner often does **not** draw embedded
   `MISSION_ITEM_INT` messages from the tlog automatically. Switch back to
   **Flight Data** so the route stays overlaid while icons move.

2. **Open the merged tlog**  
   **Flight Data → Ctrl+F → Telemetry Logs** (or **Data → Telemetry Logs**) →
   browse to `multivehicle_sync.tlog` → open / play.

3. **Show all vehicles**  
   Enable MAVLink system IDs **1, 2, 3** and **11, 12, 13** in the vehicle /
   map list (naming varies by MP version — look for “Vehicles” or the map
   legend). Without 11–13 you only see EKF and cannot judge spoof miss distance.

   | Sysid | Track |
   |------:|-------|
   | 1 / 2 / 3 | EKF `GLOBAL_POSITION_INT` (UAV 0 / 1 / 2) |
   | 11 / 12 / 13 | SIM truth projected as `GLOBAL_POSITION_INT` |

4. **Add live metrics to the HUD**  
   Merged tlogs emit `NAMED_VALUE_FLOAT` (~1 Hz) on each EKF sysid:

   | Name | Meaning |
   |------|---------|
   | `EKF_SIM_M` | EKF vs SIM horizontal error (m) |
   | `MISS_CNT` | Cumulative miss events |
   | `HOLD_CNT` | Cumulative detect / hold events |
   | `DET_CNT` | Cumulative recoveries |
   | `FAVG_SCR` / `ACFL_SCR` | Latest anomaly scores |
   | `ATK_ON` | Attack active (0 / 1) |

   In Mission Planner: **Status** tab → **Quick** (double-click a name to pin),
   HUD **right-click → User Items**, and/or the **Tuning** graph under the map.
   Pin at least `EKF_SIM_M`, `MISS_CNT`, and `HOLD_CNT`.

5. **Play and compare**  
   - **Clean:** icons 1↔11, 2↔12, 3↔13 stay stacked; `EKF_SIM_M` stays small.  
   - **FedAvg miss:** EKF icon slides away from its SIM twin; `EKF_SIM_M`
     climbs; watch for miss / break outcomes in the packed README.  
   - **ACFL hold:** spoof stops / mission restores; EKF re-converges toward SIM;
     `HOLD_CNT` / `DET_CNT` rise while max `EKF_SIM_M` stays bounded.

6. **Playback tips**  
   - Use MP’s play / pause / speed controls; start near attack onset (~15 s in
     most attack scenes).  
   - Keep map zoom wide enough to see all three UAVs and their SIM twins.  
   - Prefer one controller log at a time; open the matching `fedavg` and `acfl`
     folders side-by-side on disk so you can swap quickly.  
   - If only one vehicle appears, re-check that multi-vehicle display is on and
     sysids 11–13 are not filtered out.

## Docker

ACFL has a compose stack next to the existing timeseries / CAE images
(see `docker/DOCKER.md`). From repo root — needs
`data/train/packets/packet_client_00{0,1,2}.csv`.

**Linux / macOS**

```bash
docker compose -f docker/docker-compose.acfl.yml up --build

# Optional Byzantine poisoning on client_2
ACFL_ATTACK_TYPE=byzantine ACFL_ATTACK_CLIENTS=client_2 \
  docker compose -f docker/docker-compose.acfl.yml up --build
```

**Windows (PowerShell)**

```powershell
docker compose -f docker/docker-compose.acfl.yml up --build

$env:ACFL_ATTACK_TYPE = "byzantine"
$env:ACFL_ATTACK_CLIENTS = "client_2"
docker compose -f docker/docker-compose.acfl.yml up --build
```

Server listens on host port **8090**. Checkpoints and
`acfl_trust_scores.json` land under `fl-time-series/checkpoints/`.

## Tests

```bash
# Linux / macOS / WSL
pytest tests/ -v
```

```powershell
# Windows PowerShell
pytest tests/ -v
```

## Outputs during a single FL run

Under `fl-time-series/checkpoints/`:

- `acfl_trust_scores.json` — per-round client trust
- `acfl_round_reports.json` — validation / aggregation diagnostics
