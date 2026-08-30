# -*- coding: utf-8 -*-
"""
T2I-CompBench 2D Spatial Evaluation Script for SKG-Diff.
Generates 3,000 spatial compositional samples and interfaces with UniDet detector.
"""
import argparse
import os
import json
from tqdm import tqdm
from skg_diff import SKGDiffSD3Pipeline, load_knowledge_graph


def main():
    parser = argparse.ArgumentParser(description="Evaluate SKG-Diff on T2I-CompBench 2D Spatial")
    parser.add_argument("--spatial_prompts", type=str, default="data/spatial_val.txt", help="Path to T2I-CompBench spatial prompts")
    parser.add_argument("--kg_path", type=str, default="datasets/coco_kg/full_kg.jsonl", help="Path to Knowledge Graph")
    parser.add_argument("--out_dir", type=str, default="outputs/t2i_compbench/spatial_sd3", help="Output directory")
    parser.add_argument("--strength", type=float, default=0.65, help="SDEdit strength")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    kg_index = load_knowledge_graph(args.kg_path) if os.path.exists(args.kg_path) else None
    pipeline = SKGDiffSD3Pipeline(kg_index=kg_index)

    with open(args.spatial_prompts, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]

    print(f"[T2I-CompBench] Generating {len(prompts)} spatial benchmark images...")
    for idx, prompt in enumerate(tqdm(prompts)):
        out_file = os.path.join(args.out_dir, f"{idx:05d}.png")
        if os.path.exists(out_file):
            continue
        img, _ = pipeline.generate(prompt=prompt, strength=args.strength, target_size=(512, 512))
        img.save(out_file)

    print(f"[T2I-CompBench] Generation finished! Outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
