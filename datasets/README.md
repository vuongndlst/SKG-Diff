# Datasets & Knowledge Graph Preparation

To replicate the benchmarks or run full evaluation on your local machine / cluster, organize your dataset directory as follows:

```text
datasets/
├── coco_stuff/
│   ├── val2017/                  # COCO 2017 Validation Images (*.jpg)
│   └── annotations/              # Stuff & Thing segmentation maps
├── vs_genome/
│   ├── VG_100K/                  # Visual Genome Raw Images (*.jpg)
│   └── scene_graphs.json         # Scene graph annotations
├── coco_kg/
│   └── full_kg.jsonl             # Extracted COCO-KG Knowledge Graph nodes & edges
└── vg_kg/
    └── vg_full_kg.jsonl          # Extracted Visual Genome Knowledge Graph
```

### Pre-packaged Sample Lists
Pre-indexed evaluation manifests are provided directly in `data/` for instantaneous reproduction:
- `data/coco_val2017_samples.json`: Official 2,048 COCO-Stuff benchmark test samples.
- `data/vg_test_samples.json`: Official 5,088 Visual Genome test split samples.
- `data/t2i_compbench_spatial.txt`: 3,000 spatial relation prompts for T2I-CompBench.
