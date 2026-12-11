<a name="readme-top"></a>

<h1 align="center">B-ReKV</h1>

<h3 align="center">
Budget-Adaptive Receiver-Aware KV Communication for Efficient LLM Collaboration
</h3>

<p align="center">
  Anyuan Xu<sup>1</sup>, Peng Wang<sup>1</sup>, Wenjie Lu<sup>2</sup>, Yongzhe Chang<sup>3</sup>,
  Chao Huang<sup>1</sup>, Lu Yin<sup>4</sup>, Naiqiang Tan<sup>2</sup>, Li Shen<sup>1*</sup>
</p>

<p align="center">
  <sup>1</sup>Shenzhen Campus of Sun Yat-sen University &nbsp;·&nbsp;
  <sup>2</sup>Didi Research &nbsp;·&nbsp;
  <sup>3</sup>Tsinghua University &nbsp;·&nbsp;
  <sup>4</sup>Shenzhen University of Advanced Technology
</p>

<!-- TODO: Replace the placeholder `#` links below with your arXiv and Paper URLs once published -->
<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/AAAI-2027-2D8CFF.svg" alt="AAAI 2027"></a>
  <a href="#"><img src="https://img.shields.io/badge/arXiv-Coming_Soon-B31B1B.svg?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="#"><img src="https://img.shields.io/badge/Paper-Coming_Soon-5B4BDB.svg?logo=adobeacrobatreader&logoColor=white" alt="Paper"></a>
  <a href="https://github.com/xay2001/B-ReKV"><img src="https://img.shields.io/badge/Code-GitHub-181717.svg?logo=github" alt="Code"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License"></a>
</p>

---

<p align="center">
  <img src="assets/teaser.png" alt="Natural-language, layer-wise KV, and B-ReKV token-wise communication" width="880">
</p>

## 💡 Introduction

**B-ReKV** is a training-free latent communication framework that **revisits the KV cache as a fine-grained communication medium between collaborating LLMs**.  
Instead of generating lengthy intermediate text messages or transmitting complete Transformer layers indiscriminately, the receiver sends a compact **layer-wise query sketch**, and the sender selects and returns **only the query-relevant KV tokens** needed to answer the receiver's query.

Key features of **ReKV** and **B-ReKV**:

- **Receiver-Aware Token Selection (`ReKV`)**: Matches a compact receiver query sketch ($w=8$ trailing query vectors per layer) against sender context keys to isolate dispersed supporting evidence at token granularity rather than coarse layer granularity.
- **Evidence-Coverage Adaptive Budgeting (`B-ReKV`)**: Converts the concentration of the matching-score distribution into query- and layer-specific retention budgets using a single global coverage rule—transmitting only **~32%** of the KV cache on average without per-task ratio tuning.
- **Training-Free & Compatible Across Shared-Base Checkpoints**: Operates directly on existing KV caches with standard Hugging Face Transformers, supporting both identical checkpoints and differently post-trained checkpoints from a shared base architecture (Llama, Qwen, and Falcon families).

<p align="center">
  <img src="assets/pipeline.png" alt="Overview of the four-stage B-ReKV protocol" width="960">
</p>

The online protocol consists of four lightweight stages (keeping Layer 1 in full and sparsifying Layers $2\dots N$):
1. **Context & Query Encoding**: The sender prefills its long context locally; upon query arrival, the receiver runs a query-only prefill and sends a compact layer-wise query sketch.
2. **Receiver-Aware Token Scoring**: The sender computes token-level matching scores between the receiver's query sketch and its local keys (no sender-side autoregressive decoding).
3. **Evidence-Coverage Budgeting**: `ReKV` retains a fixed target ratio $r$, whereas `B-ReKV` adapts the per-layer budget $r_l = \mathrm{clip}(s \cdot r_l^{\mathrm{cov}}, r_{\min}, r_{\max})$ to the concentration of matching scores.
4. **Sparse KV Transfer**: Selected keys and values are gathered in original positional order (preserving RoPE phases) and injected at the receiver for final answer generation.

---

## 🔔 News

- **[2026-12]** 🎉 **B-ReKV** has been accepted to **AAAI 2027**!
- **[2026-12]** 🚀 Official code implementation (including the `causal_mask_v2` sparse-prefill fix and adapted query-aware selector baselines) is now publicly available!
- **[Coming Soon]** 📄 Extended arXiv version with full supplementary analysis and real-network / NCCL GPU-direct deployment studies — *link coming soon*.

---

## 📊 Experiments Overview

### ⭐ Main Results

Evaluated across **7 sender–receiver configurations** (4 homogeneous + 3 differently post-trained heterogeneous pairs) and **8 contextual reasoning & multi-hop QA benchmarks** (plus 5 full-size extended tasks including summarization and code completion):

- **Table 1 — Heterogeneous Cross-Checkpoint Collaboration**  
  <p align="center">
    <img src="assets/main_table1.png" alt="Table 1: Communication results on two heterogeneous post-trained model pairs" width="920">
  </p>

- At ~30% KV retention across all **56 model-pair × task cells**, `ReKV` averages **0.396** vs. **0.257** for layer-wise `KVComm` (winning **42/56** cells).
- On HotpotQA token-level attribution, **51.5%** of `ReKV`'s top-20 selected content tokens fall inside gold supporting facts, compared with **6.4%** for value-norm eviction and **5.6%** for random selection.

### ⚡ Adaptive Budgeting & Systems Efficiency

<p align="center">
  <img src="assets/budget_distribution.png" alt="Per-task adaptive budget distributions" width="430">
  &nbsp;&nbsp;
  <img src="assets/matched_budget_pareto.png" alt="Matched-budget accuracy-communication Pareto curve" width="430">
</p>

- **~32% average KV transmission**: A single global `B-ReKV` rule ($w=8, \tau=0.95, s=0.75$) dynamically adapts per-query budgets across tasks (0.24–0.40) and matches budget-interpolated fixed `ReKV` across all 56 cells while outperforming `ValueNorm/Evict` (`+0.092`) and `Random` (`+0.127`).
- **1.53×–5.00× compute-path speedup**: Eliminating sender-side autoregressive decoding cuts local compute latency substantially over receiver-aware natural-language debate (`RA-NLD`).
- **Real-system deployment**: On co-located GPUs via NCCL P2P, `B-ReKV` reduces end-to-end latency by **42.9%–58.7%** (**2.11× / 1.38×** faster than `RA-NLD` on MFQA-en / TriviaQA with 100% bit-identical answers); across two hosts over 9 shaped bandwidth/RTT regimes, `B-ReKV` achieves **1.76×–4.67×** speedup on HotpotQA.

---

## 🛠️ Getting Started

### ⚙️ Environment Setup

Python 3.10+ and a CUDA GPU with BF16 support are recommended.

```bash
conda create -n brekv python=3.10 -y
conda activate brekv

pip install -r requirements.txt
```

Optionally set your Hugging Face cache directory to avoid repeated model/dataset downloads:

```bash
export HF_HOME=/path/to/huggingface
export HF_DATASETS_CACHE=$HF_HOME
```

> **Note:** Model arguments accept Hugging Face model IDs or local directories. Gated checkpoints (e.g., Llama-3) require prior Hugging Face authentication (`huggingface-cli login`). Public benchmarks (`hotpotqa`, `musique`, `multifieldqa_en`, `twowikimqa`, etc.) are downloaded automatically via `datasets`.

### 📂 Repository Structure

```text
B-ReKV/
├── com.py                    # Main CLI entry point
├── models.py                 # Core ReKV & B-ReKV communication protocol
├── model_attn.py             # Attention tracing & sparse-prefix causal masking (causal_mask_v2)
├── transfer_selectors.py     # Controlled query-aware selector adapters (QUEST / SnapKV transfer)
├── eval.py                   # Benchmark evaluation & bidirectional byte/latency accounting
├── models_ac.py              # Activation Communication (AC) baseline
├── models_cipher.py          # CIPHER embedding communication baseline
├── layer_importance.py       # Layer-wise KVComm importance utilities
├── dataloader/               # Dataset loaders for QA, reasoning, summarization & code tasks
├── utils/                    # Metric computation (F1, EM, ROUGE-L) & helpers
├── scripts/
│   ├── run_rekv.sh           # Fixed-budget ReKV quick launcher
│   └── run_brekv.sh          # Budget-adaptive B-ReKV quick launcher
├── assets/                   # Figures used in README
├── requirements.txt
└── LICENSE
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/xay2001/B-ReKV.git
cd B-ReKV
```

### 2. Run with Quick Launchers

#### 🔹 Fixed-Budget ReKV (`w=8`, `r=0.30`)

```bash
MODEL_A=meta-llama/Llama-3.1-8B-Instruct \
MODEL_B=meta-llama/Llama-3.1-8B-Instruct \
TASK=hotpotqa LIMIT=50 bash scripts/run_rekv.sh
```

#### 🔹 Budget-Adaptive B-ReKV (`w=8`, `tau=0.95`, `scale=0.75`)

```bash
MODEL_A=meta-llama/Llama-3.1-8B-Instruct \
MODEL_B=meta-llama/Llama-3.1-8B-Instruct \
TASK=hotpotqa LIMIT=50 bash scripts/run_brekv.sh
```

#### 🔹 Heterogeneous Cross-Checkpoint Collaboration

```bash
MODEL_A=huihui-ai/Llama-3.2-3B-Instruct-abliterated \
MODEL_B=suayptalha/DeepSeek-R1-Distill-Llama-3B \
TASK=hotpotqa LIMIT=50 bash scripts/run_brekv.sh
```

| Environment Variable | Default | Description |
| --- | --- | --- |
| `MODEL_A` | `meta-llama/Llama-3.1-8B-Instruct` | Sender model ID or local path |
| `MODEL_B` | `$MODEL_A` | Receiver model ID or local path |
| `TASK` | `hotpotqa` | Task name (`hotpotqa`, `musique`, `multifieldqa_en`, `twowikimqa`, etc.) |
| `LIMIT` | `50` | Number of evaluated examples (`0` for the full split) |
| `GPU` | `0` | Visible CUDA device index |
| `OUTPUT` | `outputs/<method>` | Directory for saving run snapshots and protocol metrics |

### 3. Direct CLI Usage (`com.py`)

For custom ablations (e.g., varying query sketch precision, window size, or selector baselines), invoke `com.py` directly:

```bash
python com.py \
  --device cuda:0 --do_test --test_task hotpotqa --limit 50 \
  --model_A meta-llama/Llama-3.1-8B-Instruct \
  --model_B meta-llama/Llama-3.1-8B-Instruct \
  --merge --merge_mode evict --score_mode receiver \
  --query_sketch_mode bf16 --recv_window 8 --first_layer_mode full \
  --merge_sink 4 --merge_recent 8 --budget_mode coverage \
  --budget_min 0.05 --budget_max 0.70 \
  --coverage_tau 0.95 --coverage_scale 0.75 \
  --snapshot_path outputs/brekv --run_name brekv_hotpotqa
```

#### Key CLI Arguments

- `--score_mode`: Token ranking signal (`receiver`, `value_norm`, `random`, `quest_transfer`, `snapkv_transfer`).
- `--query_sketch_mode`: Reverse-channel representation (`bf16`, `int8`, `token_ids`).
- `--recv_window`: Number of trailing receiver query vectors $w$ in the query sketch (default `8`).
- `--budget_mode`: `fixed` (with `--merge_ratio`, e.g., `0.30`) for `ReKV`, or `coverage` (with `--coverage_tau 0.95 --coverage_scale 0.75`) for `B-ReKV`.
- `--first_layer_mode`: First-layer retention policy (`full` by default).

Outputs are saved under `outputs/` with full run metadata, aggregate accuracy, realized KV budget $\rho$, and bidirectional byte statistics.

---

## 📚 Citation

<!-- TODO: Add arXiv eprint / official AAAI proceedings page numbers once available -->
💫 If you find **B-ReKV** helpful for your research, please consider giving us a star ⭐ and citing our paper:

```bibtex
@inproceedings{xu2027brekv,
  title     = {B-ReKV: Budget-Adaptive Receiver-Aware KV Communication for Efficient LLM Collaboration},
  author    = {Anyuan Xu and Peng Wang and Wenjie Lu and Yongzhe Chang and Chao Huang and Lu Yin and Naiqiang Tan and Li Shen},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

---

## 🤝 Acknowledgement

This codebase builds upon the open-source evaluation scaffolding of [KVComm](https://github.com/shi-xinyu/KVComm) and [Hugging Face Transformers](https://github.com/huggingface/transformers). We thank the authors for making their implementations publicly available.

## 📄 License

This project is released under the [Apache 2.0 License](LICENSE).
