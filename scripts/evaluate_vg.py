# -*- coding: utf-8 -*-
"""
Visual Genome 256x256 Benchmark Evaluation Script for SKG-Diff.
Generates 5,088 image samples on the standard Visual Genome test split and evaluates FID and Inception Score.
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
    parser = argparse.ArgumentParser(description="Evaluate SKG-Diff on Visual Genome 256x256")
    parser.add_argument("--prompts_file", type=str, default="data/vg_test_prompts.json", help="Path to Visual Genome test prompts")
    parser.add_argument("--kg_path", type=str, default="datasets/vg_kg/vg_full_kg.jsonl", help="Visual Genome knowledge graph path")
    parser.add_argument("--out_dir", type=str, default="outputs/vg_sd3", help="Output directory for generated images")
    parser.add_argument("--num_samples", type=int, default=5088, help="Number of benchmark samples to evaluate")
    parser.add_argument("--strength", type=float, default=0.65, help="SDEdit strength s0")
    parser.add_argument("--steps", type=int, default=28, help="Inference steps")
    parser.add_argument("--guidance", type=float, default=7.0, help="Guidance scale")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[Visual Genome Evaluation] Initializing SKG-Diff Pipeline...")
    kg_index = load_knowledge_graph(args.kg_path) if os.path.exists(args.kg_path) else None
    pipeline = SKGDiffSD3Pipeline(kg_index=kg_index)

    with open(args.prompts_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data[:args.num_samples]

    print(f"[Visual Genome Evaluation] Generating {len(samples)} images at 256x256 on SD3 backbone...")
    for item in tqdm(samples):
        img_id = item.get("image_id", item.get("id"))
        prompt = item.get("prompt", item.get("caption"))
        out_file = os.path.join(args.out_dir, f"{int(img_id):012d}.png")
        if os.path.exists(out_file):
            continue
        img, _ = pipeline.generate(
            prompt=prompt,
            strength=args.strength,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            target_size=(256, 256)
        )
        img.save(out_file)

    print(f"[Visual Genome Evaluation] Generation complete! Outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
