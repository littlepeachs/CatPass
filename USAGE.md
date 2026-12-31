<p align="center">
  <b>English</b> &nbsp; | &nbsp; <a href="USAGE.zh-CN.md"><kbd> 简体中文 </kbd></a>
</p>

# CatPass user guide

[Quick start](README.md) · [GitHub](https://github.com/littlepeachs/CatPass) · [Hugging Face](https://huggingface.co/littlepeachs/CatPass)

## Your own reaction

Follow the [installation instructions](README.md) and run the demo once to fetch Unified weights. Use one NumPy NPZ file per reaction. Inspect the generated example under `run-demo-*/inputs/`, then put your own files in `my-inputs/`. Choose a new output directory each time.

```bash
python predict.py my-inputs run-custom --model Unified --batch-size 4
```

Keep atom order, slab frame and periodic image conventions aligned at both endpoints. Fixed atoms retain their reactant positions. Use numerical arrays and scalar strings without pickled objects.

| NPZ key | Shape | Meaning |
|---|---|---|
| `atomic_numbers` | N | Atomic numbers |
| `tags` | N | 0 bulk, 1 surface, 2 adsorbate |
| `movable_mask` | N | Boolean mask including all adsorbates |
| `cell`, `pbc` | 3 × 3, 3 | Cell vectors as rows in Å, all axes periodic |
| `reactant_positions`, `product_positions` | N × 3 | Cartesian coordinates in Å |
| `reference_energies_eV` | 2 | Optional DPA4-Beta OC20M energies in R, P order. Omit for online evaluation |
| `path_uid`, `sample_index` | scalar | Optional identifier and MolGEN noise index |

Each output NPZ contains `path_uid`, `positions` (Å), `energy_eV` and `barrier_eV`. The forward barrier equals the DPA4 candidate energy minus the reactant energy, without clipping. A completed run writes `complete.json`.

## Weights

The demo reuses local weights. To prepare all models for offline use, run the following command from the repository root.

```bash
hf download littlepeachs/CatPass --include 'weights/*.pt' --local-dir .
```

CatPass uses DPA4-Beta with the OC20M head for conditioning and scoring. MolGEN-PBC uses it for scoring only. MolGEN-PBC uses 20 Euler steps and a device-specific seed of 7351 plus `sample_index` (default 0). Short contacts can lead to extreme energies.

## Evaluate your predictions

Supply a CSV with one row per prediction and columns `path_uid` and `reference_eV`. If a `status` column is present, only rows marked `scored` contribute to the metrics. Pass `--inputs` to check fixed atoms. Add `--references` to compute adsorbate RMSD using matching NPZ filenames with `positions` in Å, consistent identifiers and the same atom order.

```bash
python score.py barriers.csv run-custom --inputs my-inputs
```

## OC20NEB

Extract the [official ASE trajectories](https://dl.fbaipublicfiles.com/opencatalystproject/data/oc20neb/oc20neb_dft_trajectories_04_23_24.tar.gz) and supply the parent of the three reaction directories. The converter reads endpoints from the final band. The paper compares 635 of 932 reactions against DFT, excluding 291 barrierless paths, five missing mappings and one flagged zero-energy DFT peak. Conversion includes all trajectories. Supply your own annotated CSV for scoring, using the trajectory filename including `.traj` as `path_uid`.

```bash
python prepare_oc20neb.py dft_trajs_for_release oc-inputs
python predict.py oc-inputs run-oc --batch-size 16
python score.py oc-barriers.csv run-oc --inputs oc-inputs
```

## Figure 6. Alloy screening and multistep reaction networks

Supply a CSV with one row per site and columns `template`, `material`, `reaction`, `reference_eV` and `unified_eV`. Use template identifiers such as `dissociation_01` corresponding to the step numbers in [NETWORKS](Figure/evaluate.py).

```bash
python Figure/evaluate.py sites.csv
```

Each method selects its minimum barrier independently for each material and reaction. The script ranks materials for templates with at least 50 materials and compares bottleneck barriers for materials covering all network steps. In the paper, Unified recovered 93 of 144 Top-3 slots across 48 templates, including five exactly ordered triples. The table summarizes the paper’s network results.

| Network | Steps | Spearman ρ | Correct bottleneck | Step MedAE |
|---|---:|---:|---:|---:|
| C1 syngas | 6 | 0.980 | 59/62 | 0.017 eV |
| NH₃ decomposition | 3 | 0.950 | 83/96 | 0.013 eV |
| C2 ketene | 4 | 0.926 | 41/51 | 0.025 eV |
