# Journal seed‑42 checkpoint pack (TinyPacketCNN)

Curated **final-round** `server_checkpoint.pt` files from the main manuscript
matrix (`config_classification_drone`, 12 rounds, seed **42** only).

| Attacks | Defenders |
|---------|-----------|
| `byzantine`, `gradient_scaling`, `backdoor` | `fedavg`, `acfl_full`, `krum`, `coordinate_median`, `trimmed_mean` |

Layout matches the journal harness names so Layer‑3 tools can point here:

```bash
# Linux / macOS / WSL
python3 benchmarks/run_drone_combined_layer3_benchmark.py --layer3-only \
  --checkpoint-root fl-time-series/checkpoints/acfl_journal_seed42 \
  --seeds 42

# Windows PowerShell
python benchmarks/run_drone_combined_layer3_benchmark.py --layer3-only `
  --checkpoint-root fl-time-series/checkpoints/acfl_journal_seed42 `
  --seeds 42
```

Mission Planner demos prefer the smaller pair under `../acfl_examples/`
(Byzantine / FedAvg vs ACFL). Probes: `../acfl_probes_sitl.pt`.

Full 10‑seed tables still require re-running
`benchmarks/run_drone_journal_benchmark.py` on the SITL packet dataset.
