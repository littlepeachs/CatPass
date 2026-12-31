<p align="center">
  <b>English</b> &nbsp; | &nbsp; <a href="README.zh-CN.md"><kbd> 简体中文 </kbd></a>
</p>

<p align="center">
  <img src="Figure/CatPass.png" width="390" alt="CatPass">
</p>

<p align="center">
  <strong>Force-guided flow matching unlocks transition-state kinetics for heterogeneous catalyst discovery</strong>
</p>

<p align="center">
  <a href="https://github.com/littlepeachs/CatPass"><b>GitHub</b></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/littlepeachs/CatPass"><b>Hugging Face</b></a> &nbsp; · &nbsp;
  <a href="USAGE.md"><b>User guide</b></a>
</p>

**CatPass** predicts a transition-state candidate and the forward activation barrier from the reactant and product structures on a periodic catalyst surface. CatPass-Unified uses atomic forces from DPA4-Beta to guide a second pass through the same generator, then refines the structure in one step.

This release provides inference code and frozen weights. Datasets, individual reaction records and training code are excluded.

## Quick start

Use Linux and Python 3.12. The example uses CUDA 12.8. On a CPU-only machine, skip the first pip command. Inference runs on CPU when CUDA is unavailable.

```bash
git clone https://github.com/littlepeachs/CatPass.git
cd CatPass
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python demo.py --predict
```

The demo uses ASE to build synthetic endpoints for H₂ dissociation on Pt(111), downloads missing weights and saves inputs and predictions under a new `run-demo-*/` directory. Run `python demo.py` to generate just the input without downloading weights.

The idealized structures are unrelaxed and intended only for testing. The raw energy difference between the candidate and reactant can be negative and is unsuitable as a reference barrier.

| Model | How it works | Run |
|---|---|---|
| **Unified** | Two passes with shared weights | `python demo.py --predict` |
| Cascade | Two separate generators | `python demo.py --predict --model Cascade` |
| Fast | One pass and a wide refiner | `python demo.py --predict --model Fast` |
| [MolGEN-PBC](catpass/molgen.py) | Periodic MolGEN baseline | `python demo.py --predict --model MolGEN-PBC` |

## Figure 1. Dataset and model architecture

[![Figure 1. CatPass-239k dataset construction and CatPass-Unified architecture](Figure/fig1.png)](Figure/fig1.png)

**a** · CatPass-239k contains 239,000 CI-NEB pathways across 3,296 materials, 88 reaction templates and 55 elements.

**b** · CatPass-Unified combines a periodic equivariant Flow-DiT, online force feedback and a single-step refiner. The deployed model has 13.26 million parameters.

## Benchmark summary

The table summarizes **CatPass-Unified** barrier errors. Val500 and OOD500 are subsets. The paper reports a median absolute barrier error of **0.0703 eV** across all 30,678 OOD reactions.

| Dataset | Scored | MAE (eV) | MedAE (eV) | Error ≤ 0.2 eV |
|---|---:|---:|---:|---:|
| Val500 | 500 | 0.17935 | 0.05768 | 73.80% |
| OOD500 | 500 | 0.18051 | 0.06816 | 74.40% |
| OC20NEB | 635 of 932 | 0.29343 | 0.12498 | 61.73% |

[Run on your own structures](USAGE.md) · [Figure 6 evaluation code](Figure/evaluate.py)

CatPass is designed for screening. Check saddle order and reaction connectivity before using a candidate for kinetic analysis. DPA4-Beta uses the [CC BY-NC 4.0 license](THIRD_PARTY.md).
