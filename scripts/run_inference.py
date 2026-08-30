# -*- coding: utf-8 -*-
"""
Single-Prompt / Scene Graph CLI Inference Script for SKG-Diff.
"""
import argparse
import os
from skg_diff import SKGDiffSD3Pipeline, load_knowledge_graph


def main():
    parser = argparse.ArgumentParser(description="SKG-Diff Inference Demo")
    parser.add_argument("--prompt", type=str, required=True, help="Input text caption/prompt")
    parser.add_argument("--model", type=str, default="stabilityai/stable-diffusion-3-medium-diffusers", help="SD3 Model Path")
    parser.add_argument("--kg_path", type=str, default=None, help="Path to Knowledge Graph jsonl")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--strength", type=float, default=0.65, help="SDEdit strength parameter s0")
    parser.add_argument("--steps", type=int, default=28, help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=7.0, help="Classifier-free guidance scale")
    parser.add_argument("--height", type=int, default=512, help="Image height")
    parser.add_argument("--width", type=int, default=512, help="Image width")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    kg_index = None
    if args.kg_path and os.path.exists(args.kg_path):
        kg_index = load_knowledge_graph(args.kg_path)

    pipeline = SKGDiffSD3Pipeline(model_id_or_path=args.model, kg_index=kg_index)
    image, canvas = pipeline.generate(
        prompt=args.prompt,
        strength=args.strength,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        target_size=(args.width, args.height),
    )

    out_path = os.path.join(args.out_dir, "generated_image.png")
    canvas_path = os.path.join(args.out_dir, "layout_canvas.png")

    image.save(out_path)
    canvas.save(canvas_path)
    print(f"Generated image saved to: {out_path}")
    print(f"Grounding canvas saved to: {canvas_path}")


if __name__ == "__main__":
    main()
