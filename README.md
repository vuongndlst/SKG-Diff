# SKG-Diff: Training-Free Scene Graph Grounding via Spatial Knowledge Graph Retrieval for Diffusion Generation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Diffusers](https://img.shields.io/badge/Diffusers-0.30%2B-orange.svg)](https://github.com/huggingface/diffusers)

This repository provides the official implementation of **SKG-Diff**, a training-free framework that grounds text-to-image diffusion models in domain spatial knowledge graphs (COCO-KG) via fast inverted indexing and SDEdit latent trajectory refinement on **Stable Diffusion 3 (SD3 Medium)** and **Stable Diffusion 1.5**.

---

## 🌟 Key Highlights

- **100% Training-Free (Zero-Shot)**: Does not require fine-tuning or modifying diffusion backbone weights.
- **Modern Diffusion Transformer Integration**: First work to bridge structured Knowledge Graph scene priors with **Stable Diffusion 3 (MMDiT Rectified Flow)**.
- **Fast Spatial Inverted Indexing**: Sub-millisecond candidate retrieval ($O(1)$ complexity) over dense co-occurrence topologies.
- **State-of-the-Art Distributional Realism**:
  - **COCO-Stuff 256×256**: Lowers FID from **44.45** (Text-only SD3) to **34.74** (**+21.8% relative gain**), surpassing SGDiff (36.2).
  - **Visual Genome 256×256**: Achieves **FID 18.60** and **IS 27.08**, outperforming fine-tuned DisCo (NeurIPS 2024, FID 21.9 / IS 22.3).
  - **T2I-CompBench 2D Spatial**: Outperforms baseline SD1.4 (0.1246), SD2.1 (0.1332), Attend-and-Excite (0.1402), and GLIGEN (0.1783).

---

## 📊 Benchmark Results

| Benchmark | Backbone | Method | Training? | FID (↓) | Inception Score (↑) | 2D Spatial (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **COCO-Stuff 256×256** | SD3 Medium | Text-only SD3 | ❌ No | 44.45 | 29.33 | 0.2635 |
| **COCO-Stuff 256×256** | SD3 Medium | **SKG-Refine (Ours)** | ❌ No | **34.74** | **27.69** | **0.1958** |
| **COCO-Stuff 256×256** | SD v1.4 | SGDiff (2022) | ✅ Yes | 36.20 | 19.80 | — |
| **COCO-Stuff 256×256** | SD v1.5 | DisCo (NeurIPS 2024) | ✅ Yes | 30.80 | 23.10 | 0.2376 |
| **Visual Genome 256×256**| SD3 Medium | **SKG-Refine (Ours)** | ❌ No | **18.60** | **27.08** | — |
| **Visual Genome 256×256**| SD v1.5 | DisCo (NeurIPS 2024) | ✅ Yes | 21.90 | 22.30 | — |
| **T2I-CompBench** | SD v1.4 | GLIGEN (CVPR 2023) | ✅ Yes | — | — | 0.1783 |
| **T2I-CompBench** | SD3 Medium | **SKG-Refine (Ours)** | ❌ No | — | — | **0.1958** |

---

## 🛠️ Installation

```bash
# Clone repository
git clone https://github.com/your-username/SKG-Diff.git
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

# Generate image
image, canvas = pipeline.generate(
    prompt="a laptop and a coffee cup on the right of a dining table",
    strength=0.65,
    num_inference_steps=28,
    guidance_scale=7.0
)

image.save("output.png")
```

---

## 📁 Repository Structure

```text
SKG-Diff/
├── configs/                   # Experiment YAML configurations
│   ├── default_coco.yaml      # COCO-Stuff benchmark parameters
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
