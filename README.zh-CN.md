<p align="center">
  <a href="README.md"><kbd> English </kbd></a> &nbsp; | &nbsp; <b>简体中文</b>
</p>

<p align="center">
  <img src="Figure/CatPass.png" width="390" alt="CatPass">
</p>

<p align="center">
  <strong>基于原子力引导的流匹配预测过渡态动力学，助力多相催化剂发现</strong>
</p>

<p align="center">
  <a href="https://github.com/littlepeachs/CatPass/blob/main/README.zh-CN.md"><b>GitHub 代码</b></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/littlepeachs/CatPass/blob/main/README.zh-CN.md"><b>Hugging Face 权重</b></a> &nbsp; · &nbsp;
  <a href="USAGE.zh-CN.md"><b>使用指南</b></a>
</p>

**CatPass** 从周期性催化剂表面的反应物和产物结构出发，预测候选过渡态及正向反应能垒。CatPass-Unified 先生成初始结构，再利用 DPA4-Beta 计算的原子力引导同一个生成器完成第二轮预测，最后对结构做一步精修。

本次仅发布推理代码和模型权重，不提供数据集、逐条反应记录或训练代码。

## 快速上手

以下命令适用于 Linux 和 Python 3.12，示例使用 CUDA 12.8。没有 NVIDIA 显卡时可跳过第一条 pip 命令，程序会在 CPU 上运行。

```bash
git clone https://github.com/littlepeachs/CatPass.git
cd CatPass
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python demo.py --predict
```

示例用 ASE 现场构造 H₂ 在 Pt(111) 表面解离的初末态，自动下载所需权重，将输入和预测结果写入新的 `run-demo-*/` 目录。运行 `python demo.py` 可仅生成输入，无需下载权重。

这些理想化结构未弛豫，仅供测试。输出为候选结构与反应物的能量差，可能为负，不能用作参考能垒。

| 模型 | 工作方式 | 运行 |
|---|---|---|
| **Unified** | 两轮共享权重 | `python demo.py --predict` |
| Cascade | 两个生成器串联 | `python demo.py --predict --model Cascade` |
| Fast | 单轮生成与宽网络精修 | `python demo.py --predict --model Fast` |
| [MolGEN-PBC](catpass/molgen.py) | 周期性 MolGEN 基线 | `python demo.py --predict --model MolGEN-PBC` |

## 图 1　数据集与模型架构

[![图 1　CatPass-239k 数据集构建与 CatPass-Unified 模型架构](Figure/fig1.png)](Figure/fig1.png)

**a** · CatPass-239k 包含 239,000 条 CI-NEB 反应路径，覆盖 3,296 种材料、88 个反应模板和 55 种元素。

**b** · CatPass-Unified 结合周期性等变 Flow-DiT、在线力反馈和单步精修器，部署模型共有 1,326 万个参数。

## 评测汇总

下表汇总了 **CatPass-Unified** 的能垒预测误差。Val500 和 OOD500 为抽样子集。论文中全部 30,678 条分布外反应的能垒绝对误差中位数为 **0.0703 eV**。

| 数据集 | 计分条数 | MAE (eV) | MedAE (eV) | 误差 ≤ 0.2 eV 的比例 |
|---|---:|---:|---:|---:|
| Val500 | 500 | 0.17935 | 0.05768 | 73.80% |
| OOD500 | 500 | 0.18051 | 0.06816 | 74.40% |
| OC20NEB | 635 / 932 | 0.29343 | 0.12498 | 61.73% |

[预测自己的反应](USAGE.zh-CN.md) · [图 6 评估代码](Figure/evaluate.py)

CatPass 用于反应筛选。将候选结构用于动力学分析前，请独立验证鞍点阶数和反应连通性。DPA4-Beta 遵循 [CC BY-NC 4.0 非商业许可](THIRD_PARTY.md)。
