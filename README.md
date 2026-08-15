# Random exposure reveals algorithmic amplification of creator inequality on a short-video platform

Analysis code for the manuscript *"Random exposure reveals algorithmic amplification of creator inequality on a short-video platform"* (under review at *Nature Communications*).

The study exploits the KuaiRand-Pure intervention — 1.19 million uniformly random video insertions run by Kuaishou inside its production feed — as a selection-free exposure benchmark, and audits how far the standard recommender's exposure allocation departs from measured audience response (appeal). It reports (i) benchmark-free decoupling statistics, (ii) benchmark-relative excess-concentration statistics against an appeal-proportional reference, (iii) a negative-feedback (user-welfare) test, and (iv) offline composition-effect reallocation simulations.

## Requirements

- Python ≥ 3.11
- `numpy`, `pandas` (all analyses); `matplotlib` (figures only)

```bash
pip install -r requirements.txt
```

## Data setup

All data are public; no new data were collected. Download and unpack:

| Dataset | Source | Expected location (relative to this repo) |
|---|---|---|
| KuaiRand-Pure | <https://kuairand.com> (Zenodo record 10439422) | `../datasets/KuaiRand/KuaiRand-Pure/data/` |
| KuaiRand-1K | <https://kuairand.com> (same record) | `../datasets/KuaiRand/KuaiRand-1K/data/` |
| KuaiRec 2.0 | <https://kuairec.com> | `../datasets/KuaiRec/KuaiRec 2.0/data/` |

The dataset root defaults to `../datasets` next to this repository; override with the environment variable `KUAI_DATA`:

```bash
export KUAI_DATA=/path/to/datasets
```

## Reproducing the results

Run from the repository root, in order:

```bash
python m0_sanity.py       # R001-R003  pipeline, randomization uniformity, split-half reliability
python m1_main.py         # R004-R006  benchmark-free decoupling + excess concentration + decision gate
python m2_sensitivity.py  # R007-R011  gamma family, thresholds, aggregation, metrics, zero-exposure
python m2_welfare.py      # R012       negative-feedback (welfare-justification) test
python m3_policy.py       # R013       offline composition-effect policy frontier
python m4_external.py     # R014-R015  exposure-measure triangulation + KuaiRand-1K replication
python m4_kuairec.py      # R016       KuaiRec duration-adjusted convergence check
python m5_revision.py     # R017-R019  temporal-split, heterogeneity, user-strata/portfolio robustness
python make_figures.py    # Figs 1-4 (+ Table 1 data) -> ../paper/figures/
```

Every run is deterministic (single fixed seed 42, `numpy` RNG only). Each script writes machine-readable outputs to `results/R0NN_*.json`; the committed JSONs are the exact run outputs behind every number, table and figure in the manuscript.

| Results file | Paper anchor |
|---|---|
| `R004_benchmark_free.json` | appeal explains 13.5% of log-exposure variance; below-median appeal receives 24.7% |
| `R005_excess_concentration.json` | AR(10) = 3.98 [3.80, 4.17]; excess Gini share 59.9% [58.8, 61.0] |
| `R006_decision_gate.json` | creator-level Oaxaca–Blinder: 81.8% of head–tail gap unexplained |
| `R012_welfare_justification.json` | hate ratio 1.34× [1.10, 1.67] vs 82× exposure gap |
| `R013_policy_frontier.json` | ε = 20% mix: Gini −15.5%, expected clicks −1.9% [1.4, 2.3] |
| `R007`–`R011`, `R014`–`R016` | robustness, triangulation and convergence checks (Supplementary Tables S1–S8) |
| `R017`–`R019` | temporal-split, category/duration heterogeneity, user-strata and portfolio robustness (revision) |

`common.py` contains the shared estimators: beta-binomial empirical-Bayes shrinkage (method of moments), split-half reliability with Spearman–Brown correction, OLS / within-FE / Poisson-PML elasticities, excess-concentration ratio AR(k), excess Gini, creator-level Oaxaca–Blinder decomposition, exposure tiers with Wilson intervals, and the creator-cluster bootstrap.

## License

MIT — see `LICENSE`.

## Citation

If you use this code, please cite the manuscript:

> Liu, H., Zong, X., Chen, J. & Ren, X.-L. Random exposure reveals algorithmic amplification of creator inequality on a short-video platform. Under review at *Nature Communications* (2026).
