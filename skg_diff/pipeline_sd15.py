# -*- coding: utf-8 -*-
"""
SKG-Diff Pipeline for Stable Diffusion 1.5 (Classical U-Net Backbone).
"""
from typing import List, Optional, Tuple
import torch
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline

from .kg_index import KGIndex
from .sg_parser import SceneGraphParser
from .layout_compositor import LayoutCompositor


class SKGDiffSD15Pipeline:
    """
    End-to-end training-free diffusion grounding framework on Stable Diffusion v1.5.
    """

    def __init__(
        self,
        model_id_or_path: str = "runwayml/stable-diffusion-v1-5",
        kg_index: Optional[KGIndex] = None,
        dataset_image_dir: Optional[str] = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
    ):
        self.device = device
        self.torch_dtype = torch_dtype
        self.kg_index = kg_index
        self.parser = SceneGraphParser()
        self.compositor = LayoutCompositor(dataset_image_dir=dataset_image_dir)

        print(f"[SKG-Diff SD1.5] Loading SD 1.5 pipeline from {model_id_or_path}...")
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id_or_path,
            torch_dtype=torch_dtype,
            safety_checker=None,
        ).to(device)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "blurry, low quality, artifacts",
        strength: float = 0.65,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        target_size: Tuple[int, int] = (512, 512),
    ) -> Tuple[Image.Image, Image.Image]:
        sg = self.parser.parse(prompt)
        donors = self.kg_index.retrieve_donors(sg["entities"], sg["relations"], top_k=1) if self.kg_index else []
        retrieved_layout = donors[0] if donors else {"layout": []}
        canvas = self.compositor.create_canvas(retrieved_layout, target_size=target_size)

        out = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=canvas,
            strength=strength,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        ).images[0]

        return out, canvas
