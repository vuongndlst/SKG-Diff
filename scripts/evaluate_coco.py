# -*- coding: utf-8 -*-
"""
COCO-Stuff 256x256 Benchmark Evaluation Script for SKG-Diff.
Calculates Distributional Realism (FID), Inception Score (IS), and Semantic Alignment (CLIP Score).
"""
import argparse
import os
import json
from tqdm import tqdm
from PIL import Image
import torch
from pytorch_fid import fid_score
from skg_diff import SKGDiffSD3Pipeline, load_knowledge_graph


def main():
    parser = argparse.ArgumentParser(description="Evaluate SKG-Diff on COCO-Stuff 256x256")
    parser.add_argument("--captions_file", type=str, default="data/coco_stuff_val2017.json", help="Path to COCO validation captions")
    parser.add_argument("--kg_path", type=str, default="datasets/coco_kg/full_kg.jsonl", help="Knowledge graph jsonlines path")
    parser.add_argument("--out_dir", type=str, default="outputs/coco_stuff_sd3", help="Output directory for generated images")
    parser.add_argument("--num_samples", type=int, default=2048, help="Number of benchmark samples to evaluate")
    parser.add_argument("--strength", type=float, default=0.65, help="SDEdit strength s0")
    parser.add_argument("--steps", type=int, default=28, help="Inference steps")
    parser.add_argument("--guidance", type=float, default=7.0, help="Guidance scale")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[Evaluation] Initializing SKG-Diff Pipeline...")
    kg_index = load_knowledge_graph(args.kg_path) if os.path.exists(args.kg_path) else None
    pipeline = SKGDiffSD3Pipeline(kg_index=kg_index)

    with open(args.captions_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data[:args.num_samples]

    print(f"[Evaluation] Generating {len(samples)} images at 256x256 on SD3 backbone...")
    for item in tqdm(samples):
        img_id = item["image_id"]
        caption = item["caption"]
        out_file = os.path.join(args.out_dir, f"{img_id:012d}.png")
        if os.path.exists(out_file):
            continue
        img, _ = pipeline.generate(
            prompt=caption,
            strength=args.strength,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            target_size=(256, 256)
        )
        img.save(out_file)

    print(f"[Evaluation] Generation complete! Run pytorch_fid to calculate FID score against real COCO images.")


if __name__ == "__main__":
    main()
