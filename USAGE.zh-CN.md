<p align="center">
  <a href="USAGE.md"><kbd> English </kbd></a> &nbsp; | &nbsp; <b>简体中文</b>
</p>

# CatPass 使用指南

[快速上手](README.zh-CN.md) · [GitHub](https://github.com/littlepeachs/CatPass/blob/main/README.zh-CN.md) · [Hugging Face](https://huggingface.co/littlepeachs/CatPass/blob/main/README.zh-CN.md)

## 预测自己的反应

按照[首页说明](README.zh-CN.md)安装依赖，运行一次示例以获取 Unified 权重。每条反应用一个 NumPy NPZ 文件。可在 `run-demo-*/inputs/` 中查看自动生成的示例。将自己的文件放在 `my-inputs/` 下，每次使用新的输出目录。

```bash
python predict.py my-inputs run-custom --model Unified --batch-size 4
```

两端的原子顺序、表面坐标系和周期镜像需一致，固定层原子保持反应物坐标。请使用数值数组和标量字符串，避免写入 pickle 对象。

| 字段 | 形状 | 含义 |
|---|---|---|
| `atomic_numbers` | N | 原子序数 |
| `tags` | N | 0 体相，1 表面，2 吸附物 |
| `movable_mask` | N | 可动原子掩码，包含所有吸附物 |
| `cell`, `pbc` | 3 × 3, 3 | 晶格矢量按行排列，单位 Å，三个方向均周期 |
| `reactant_positions`, `product_positions` | N × 3 | 反应物和产物的笛卡尔坐标，单位 Å |
| `reference_energies_eV` | 2 | 可选，依次为反应物和产物的 DPA4-Beta OC20M 能量，省略时在线计算 |
| `path_uid`, `sample_index` | 标量 | 可选，反应标识与 MolGEN 噪声索引 |

输出 NPZ 包含反应标识 `path_uid`、候选过渡态坐标 `positions`（Å）、单点能量 `energy_eV` 和正向能垒 `barrier_eV`。能垒等于 DPA4 候选结构能量减去反应物能量，保留负值。运行结束后会写入 `complete.json`。

## 模型权重

示例程序会复用本地权重。若需离线使用所有模型，在仓库根目录运行以下命令。

```bash
hf download littlepeachs/CatPass --include 'weights/*.pt' --local-dir .
```

CatPass 使用 DPA4-Beta 的 OC20M 分支提供物理反馈并计算能量。MolGEN-PBC 仅用它评分，采样采用 20 步欧拉法，设备随机种子为 7351 加 `sample_index`（默认为 0）。原子间距过短可能导致极端能量。

## 评估自己的预测

准备一个 CSV，列名为 `path_uid` 和 `reference_eV`。每个预测标识应对应一行。若提供 `status` 列，仅统计值为 `scored` 的行。可用 `--inputs` 检查固定原子，另加 `--references` 计算吸附物 RMSD。参考目录中每个同名 NPZ 应包含 `positions`（Å），标识与原子顺序须与输入一致。

```bash
python score.py barriers.csv run-custom --inputs my-inputs
```

## OC20NEB

从原项目获取并解压[官方 ASE 轨迹](https://dl.fbaipublicfiles.com/opencatalystproject/data/oc20neb/oc20neb_dft_trajectories_04_23_24.tar.gz)，传入三个反应类型子目录的父目录。转换器提取最后一条能带的端点。本文对 932 条反应中的 635 条进行了 DFT 对照，排除 291 条无势垒路径、5 条缺少映射的路径和 1 条 DFT 峰值能量异常为零的路径。转换器处理所有轨迹，评分时请自行提供带标记的参考表，`path_uid` 为轨迹文件名（含 `.traj`）。

```bash
python prepare_oc20neb.py dft_trajs_for_release oc-inputs
python predict.py oc-inputs run-oc --batch-size 16
python score.py oc-barriers.csv run-oc --inputs oc-inputs
```

## 图 6　合金筛选与多步反应网络

使用自己的位点能垒表，每个位点一行，字段为 `template`、`material`、`reaction`、`reference_eV` 和 `unified_eV`。模板名格式见[脚本](Figure/evaluate.py)中的 `NETWORKS`，例如 `dissociation_01`。

```bash
python Figure/evaluate.py sites.csv
```

脚本对每种材料和反应分别选出参考方法与预测方法的最低位点能垒。仅统计至少包含 50 种材料的模板，并对覆盖所有步骤的材料比较瓶颈能垒。论文在 48 个模板中命中 144 个前三名名额中的 93 个，其中 5 个模板的前三名顺序完全一致。下表为论文汇总结果。

| 网络 | 步数 | Spearman ρ | 瓶颈步骤命中 | 逐步中位误差 |
|---|---:|---:|---:|---:|
| C1 合成气 | 6 | 0.980 | 59/62 | 0.017 eV |
| NH₃ 分解 | 3 | 0.950 | 83/96 | 0.013 eV |
| C2 乙烯酮 | 4 | 0.926 | 41/51 | 0.025 eV |
