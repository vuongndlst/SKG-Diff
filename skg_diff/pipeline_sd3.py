# -*- coding: utf-8 -*-
"""
SKG-Diff Pipeline for Stable Diffusion 3 (Rectified Flow Diffusion Transformer).
Implements training-free grounding via Knowledge Graph spatial layout SDEdit.
"""
from typing import List, Optional, Tuple, Union
import torch
from PIL import Image
from diffusers import StableDiffusion3Img2ImgPipeline, StableDiffusion3Pipeline

from .kg_index import KGIndex
from .sg_parser import SceneGraphParser
from .layout_compositor import LayoutCompositor


class SKGDiffSD3Pipeline:
    """
    End-to-end training-free diffusion grounding framework on Stable Diffusion 3 Medium.
    """

    def __init__(
        self,
        model_id_or_path: str = "stabilityai/stable-diffusion-3-medium-diffusers",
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

        print(f"[SKG-Diff SD3] Loading Stable Diffusion 3 pipeline from {model_id_or_path}...")
        self.pipe = StableDiffusion3Img2ImgPipeline.from_pretrained(
            model_id_or_path,
            torch_dtype=torch_dtype,
        ).to(device)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "distorted, blurry, deformed, low quality, artifacts",
        strength: float = 0.65,
        num_inference_steps: int = 28,
        guidance_scale: float = 7.0,
        target_size: Tuple[int, int] = (512, 512),
        retrieved_layout: Optional[dict] = None,
    ) -> Tuple[Image.Image, Image.Image]:
        """
        Generate grounded image from text prompt using COCO-KG spatial retrieval.
        
        Returns:
            Tuple[Image.Image, Image.Image]: (Final Generated Image, Grounding Layout Canvas)
        """
        # 1. Parse prompt into scene graph entities
        sg = self.parser.parse(prompt)

        # 2. Retrieve co-occurrence donor layout if not provided
        if retrieved_layout is None and self.kg_index:
            donors = self.kg_index.retrieve_donors(sg["entities"], sg["relations"], top_k=1)
            retrieved_layout = donors[0] if donors else {"layout": []}
        elif retrieved_layout is None:
            retrieved_layout = {"layout": []}

        # 3. Render grounding condition canvas
        canvas = self.compositor.create_canvas(retrieved_layout, target_size=target_size)

        # 4. Rectified Flow Img2Img Sampling on SD3 Backbone
        out = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=canvas,
            strength=strength,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        ).images[0]

        return out, canvas
