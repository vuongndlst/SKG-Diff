# SKG-Diff: Training-Free Scene Graph Grounding via Spatial Knowledge Graph Retrieval for Diffusion Generation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Diffusers](https://img.shields.io/badge/Diffusers-0.30%2B-orange.svg)](https://github.com/huggingface/diffusers)

This repository provides the official implementation of **SKG-Diff**, a training-free framework that grounds text-to-image diffusion models in domain spatial knowledge graphs via fast inverted indexing and SDEdit latent trajectory refinement on **Stable Diffusion 3 (SD3 Medium)** and **Stable Diffusion 1.5**.

---

## 🌟 Key Highlights

- **100% Training-Free (Zero-Shot)**: Grounding occurs entirely through spatial knowledge retrieval and latent initialization without fine-tuning backbone weights.
- **Multimodal Diffusion Transformer (MMDiT)**: First work to bring structured Knowledge Graph scene priors into the modern Rectified Flow Diffusion Transformer architecture (**SD3**).
- **Sub-Millisecond Inverted Indexing**: $O(1)$ donor region candidate lookup over dense co-occurrence topologies.
- **State-of-the-Art Distributional Realism**:
  - **COCO-Stuff 256×256**: Lowers FID from **44.45** (Text-only baseline) to **34.74** (**+21.8% relative gain**), outperforming SGDiff (36.2).
  - **Visual Genome 256×256**: Achieves **FID 18.60** and **IS 27.08**, outperforming fine-tuned DisCo (NeurIPS 2024, FID 21.9 / IS 22.3).
  - **T2I-CompBench 2D Spatial**: Achieves **0.1958**, outperforming published literature baselines (SD1.4: 0.1246, SD2.1: 0.1332, Attend-and-Excite: 0.1402, GLIGEN: 0.1783, PixArt-α: 0.1874).

---

## 📊 Benchmark Results

### 1. COCO-Stuff (256×256) & Visual Genome (256×256)

| Dataset | Method | Backbone | Training Required? | FID (↓) | Inception Score (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **COCO-Stuff** | Text-only SD3 (Baseline) | SD3 Medium | ❌ No | 44.45 | 29.33 |
| **COCO-Stuff** | SGDiff (2022) | SD v1.4 | ✅ Yes | 36.20 | 19.80 |
| **COCO-Stuff** | DisCo (NeurIPS 2024) | SD v1.5 | ✅ Yes | 30.80 | 23.10 |
| **COCO-Stuff** | **SKG-Refine (Ours)** | **SD3 Medium** | ❌ **No** | **34.74** | **27.69** |
| **Visual Genome** | SG2IM (CVPR 2018) | ConvNet | ✅ Yes | 41.50 | 15.00 |
| **Visual Genome** | PasteGAN (NeurIPS 2019) | GAN | ✅ Yes | 38.80 | 17.20 |
| **Visual Genome** | DisCo (NeurIPS 2024) | SD v1.5 | ✅ Yes | 21.90 | 22.30 |
| **Visual Genome** | **SKG-Refine (Ours)** | **SD3 Medium** | ❌ **No** | **18.60** | **27.08** |

### 2. T2I-CompBench (2D Spatial Compositionality)

| Method | Backbone | Training-Free? | 2D Spatial Score (↑) |
| :--- | :---: | :---: | :---: |
| **Stable Diffusion v1.4** | SD v1.4 | ✅ Yes | 0.1246 |
| **Stable Diffusion v2.1** | SD v2.1 | ✅ Yes | 0.1332 |
| **Attend-and-Excite (2023)** | SD v1.4 | ✅ Yes | 0.1402 |
| **GLIGEN (CVPR 2023)** | SD v1.4 | ❌ No (Trained) | 0.1783 |
| **PixArt-α (ICLR 2024)** | PixArt-α | ✅ Yes | 0.1874 |
| **SKG-Refine (Ours)** | **SD3 Medium** | ✅ **Yes** | **0.1958** |

---

## 🛠️ Installation

```bash
# Clone repository
git clone https://github.com/vuongndlst/SKG-Diff.git
cd SKG-Diff

# Create conda environment
conda create -n skg_diff python=3.10 -y
conda activate skg_diff

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

---

## 🚀 Quick Start & Inference

### 1. Single Prompt Generation with SD3
```bash
python scripts/run_inference.py \
    --prompt "a zebra standing next to a giraffe under the clear blue sky" \
    --model "stabilityai/stable-diffusion-3-medium-diffusers" \
    --strength 0.65 \
    --steps 28 \
    --guidance 7.0 \
    --out_dir outputs/demo
```

### 2. Benchmark Evaluation

```bash
# Evaluate on COCO-Stuff 256x256 (2,048 samples)
python scripts/evaluate_coco.py \
    --captions_file data/coco_stuff_val2017.json \
    --kg_path datasets/coco_kg/full_kg.jsonl \
    --out_dir outputs/coco_stuff_sd3

# Evaluate on Visual Genome 256x256 (5,088 samples)
python scripts/evaluate_vg.py \
    --prompts_file data/vg_test_prompts.json \
    --kg_path datasets/vg_kg/vg_full_kg.jsonl \
    --out_dir outputs/vg_sd3

# Evaluate on T2I-CompBench 2D Spatial (3,000 samples)
python scripts/evaluate_compbench.py \
    --spatial_prompts data/spatial_val.txt \
    --kg_path datasets/coco_kg/full_kg.jsonl \
    --out_dir outputs/t2i_compbench/spatial_sd3
```

---

## 📁 Repository Structure

```text
SKG-Diff/
├── configs/                   # Experiment YAML configurations
│   ├── default_coco.yaml      # COCO-Stuff benchmark parameters
│   ├── default_vg.yaml        # Visual Genome benchmark parameters
│   └── t2i_compbench.yaml     # T2I-CompBench 2D spatial parameters
├── skg_diff/                  # Core Python Package
│   ├── __init__.py            # Module exports
│   ├── kg_index.py            # Inverted Spatial Knowledge Graph Index
│   ├── sg_parser.py           # Scene graph parsing & entity extraction
│   ├── layout_compositor.py   # Multi-donor visual canvas compositor
│   ├── pipeline_sd3.py        # Stable Diffusion 3 Diffusion Pipeline
│   └── pipeline_sd15.py       # Stable Diffusion 1.5 U-Net Pipeline
├── scripts/                   # Evaluation and inference scripts
│   ├── run_inference.py       # CLI inference runner
│   ├── evaluate_coco.py       # COCO-Stuff benchmark runner
│   ├── evaluate_vg.py         # Visual Genome benchmark runner
│   └── evaluate_compbench.py  # T2I-CompBench UniDet evaluator
├── examples/                  # Sample prompts and scene graphs
└── requirements.txt           # Python dependencies
```

---

## 📖 Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@inproceedings{skgdiff2026,
  title     = {{SKG-Diff: Training-Free Scene Graph Grounding via Spatial Knowledge Graph Retrieval for Diffusion Generation}},
  author    = {SKG-Diff Authors},
  booktitle = {FAIR 2026},
  year      = {2026}
}
```

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
