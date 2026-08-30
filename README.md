# SKG-Diff: Training-Free Scene Graph Grounding via Spatial Knowledge Graph Retrieval for Diffusion Generation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Diffusers](https://img.shields.io/badge/Diffusers-0.30%2B-orange.svg)](https://github.com/huggingface/diffusers)

This repository contains the official implementation of **SKG-Diff**, a training-free framework that grounds text-to-image diffusion generation in domain spatial knowledge graphs (COCO-KG & VG-KG) via fast inverted indexing and SDEdit latent trajectory refinement on **Stable Diffusion 3 (SD3 Medium)** and **Stable Diffusion 1.5**.

---

## 📸 Framework Overview

![Framework Architecture](assets/framework_overview.png)

> **Overview of SKG-Diff**: Given an input prompt, the framework extracts the underlying scene graph topology, performs fast $O(1)$ inverted index retrieval over the domain Knowledge Graph to fetch matching reference layouts, renders an alpha-blended grounding condition, and performs training-free diffusion trajectory refinement.

---

## 🌟 Qualitative Comparison

![Qualitative Results](assets/qualitative_comparison.png)

*Figure: Side-by-side comparison between baseline text-to-image and SKG-Refine on complex multi-object spatial compositions.*

---

## 📊 Benchmark Results

### 1. COCO-Stuff Benchmark ($256 \times 256$, 2,048 samples)

| Method | Backbone | FID (↓) | Inception Score (↑) |
| :--- | :---: | :---: | :---: |
| **Text-only SD3 (Baseline)** | SD3 Medium | 44.45 | 29.33 |
| **SGDiff (2022)** | SD v1.4 | 36.20 | 19.80 |
| **DisCo (NeurIPS 2024)** | SD v1.5 | **30.80** | 23.10 |
| **SKG-Refine (Ours)** | **SD3 Medium** | **34.74** | **27.69** |

*Note: SKG-Refine reduces FID by **9.71 points (-21.8%)** over the matched SD3 text-only baseline in a purely training-free manner.*

---

### 2. Visual Genome Benchmark ($256 \times 256$, 5,088 samples)

| Method | Backbone | FID (↓) | Inception Score (↑) |
| :--- | :---: | :---: | :---: |
| **SG2IM (CVPR 2018)** | ConvNet | 41.50 | 15.00 |
| **PasteGAN (NeurIPS 2019)** | GAN | 38.80 | 17.20 |
| **DisCo (NeurIPS 2024)** | SD v1.5 | 21.90 | 22.30 |
| **SKG-Refine (Ours)** | **SD3 Medium** | **18.60** | **27.08** |

*Note: SKG-Refine achieves the best FID (**18.60**) and Inception Score (**27.08**) across all published methods on Visual Genome without requiring any model training.*

---

### 3. T2I-CompBench Benchmark (2D Spatial Compositionality, 3,000 samples)

| Method | Backbone | 2D Spatial Score (UniDet) (↑) |
| :--- | :---: | :---: |
| **Stable Diffusion v1.4** | SD v1.4 | 0.1246 |
| **Stable Diffusion v2.1** | SD v2.1 | 0.1332 |
| **Attend-and-Excite (ACM TOG 2023)** | SD v1.4 | 0.1402 |
| **GLIGEN (CVPR 2023)** | SD v1.4 | 0.1783 |
| **PixArt-α (ICLR 2024)** | PixArt-α | 0.1874 |
| **SKG-Refine (Ours)** | **SD3 Medium** | **0.1958** |

*Note: Evaluated across all 3,000 samples (300 official prompts × 10 random seeds) using the official UniDet 2D spatial relationship evaluator.*

---

## 🛠️ Installation

```bash
# 1. Clone repository
git clone https://github.com/vuongndlst/SKG-Diff.git
cd SKG-Diff

# 2. Create conda environment
conda create -n skg_diff python=3.10 -y
conda activate skg_diff

# 3. Install requirements
pip install -r requirements.txt
pip install -e .
```

---

## 🚀 Quick Start & Inference

### 1. Generate an Image from Text Prompt
```bash
python scripts/run_inference.py \
    --prompt "a zebra standing next to a giraffe under the clear blue sky" \
    --model "stabilityai/stable-diffusion-3-medium-diffusers" \
    --strength 0.65 \
    --steps 28 \
    --guidance 7.0 \
    --out_dir outputs/demo
```

### 2. Python API Usage
```python
from skg_diff import SKGDiffSD3Pipeline, load_knowledge_graph

# Load Knowledge Graph Index
kg_index = load_knowledge_graph("datasets/coco_kg/full_kg.jsonl")

# Initialize Pipeline
pipeline = SKGDiffSD3Pipeline(
    model_id_or_path="stabilityai/stable-diffusion-3-medium-diffusers",
    kg_index=kg_index,
    device="cuda"
)

# Run Inference
image, canvas = pipeline.generate(
    prompt="a laptop and a coffee cup on the right of a dining table",
    strength=0.65,
    num_inference_steps=28,
    guidance_scale=7.0
)

image.save("output.png")
```

---

## 🔬 Reproducibility & Benchmark Evaluation

All benchmark test sample manifests are included in `data/`:

```bash
# 1. Evaluate on COCO-Stuff 256x256 (2,048 samples)
python scripts/evaluate_coco.py \
    --captions_file data/coco_val2017_samples.json \
    --out_dir outputs/coco_stuff_sd3

# 2. Evaluate on Visual Genome 256x256 (5,088 samples)
python scripts/evaluate_vg.py \
    --prompts_file data/vg_test_samples.json \
    --out_dir outputs/vg_sd3

# 3. Evaluate on T2I-CompBench 2D Spatial (3,000 samples)
python scripts/evaluate_compbench.py \
    --spatial_prompts data/t2i_compbench_spatial.txt \
    --out_dir outputs/t2i_compbench/spatial_sd3
```

---

## 📁 Repository Structure

```text
SKG-Diff/
├── assets/                    # Figures, architecture diagrams & demo images
├── configs/                   # Experiment YAML configuration files
│   ├── default_coco.yaml      # COCO-Stuff benchmark settings
│   ├── default_vg.yaml        # Visual Genome benchmark settings
│   └── t2i_compbench.yaml     # T2I-CompBench spatial settings
├── data/                      # Evaluation lists & prompt manifests (COCO, VG, CompBench)
│   ├── coco_val2017_samples.json
│   ├── vg_test_samples.json
│   └── t2i_compbench_spatial.txt
├── datasets/                  # Dataset directory placeholders & instructions
├── skg_diff/                  # Core Python Package
│   ├── __init__.py            # Package exports
│   ├── kg_index.py            # Spatial Knowledge Graph Inverted Index
│   ├── sg_parser.py           # Scene graph extraction
│   ├── layout_compositor.py   # Multi-donor visual canvas compositor
│   ├── pipeline_sd3.py        # Stable Diffusion 3 Diffusion Pipeline
│   └── pipeline_sd15.py       # Stable Diffusion 1.5 U-Net Pipeline
├── scripts/                   # Evaluation runners & CLI tools
│   ├── run_inference.py       # Single-prompt generation CLI
│   ├── evaluate_coco.py       # COCO-Stuff benchmark runner
│   ├── evaluate_vg.py         # Visual Genome benchmark runner
│   └── evaluate_compbench.py  # T2I-CompBench UniDet evaluator
├── examples/                  # Sample prompts and scene graphs
├── requirements.txt           # Python dependencies
└── setup.py                   # Package setup
```

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
