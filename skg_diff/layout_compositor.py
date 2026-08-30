# -*- coding: utf-8 -*-
"""
Composite Layout Canvas Renderer with Feathered Alpha Blending.
Renders retrieved donor regions into an initial semantic canvas.
"""
import os
from typing import Dict, List, Optional, Tuple
from PIL import Image, ImageFilter, ImageDraw
import numpy as np


class LayoutCompositor:
    """
    Renders multi-donor reference regions onto a canvas with smooth boundary blending.
    """

    def __init__(self, dataset_image_dir: Optional[str] = None):
        self.image_dir = dataset_image_dir

    def create_canvas(
        self,
        retrieved_layout: Dict,
        target_size: Tuple[int, int] = (512, 512),
        background_color: Tuple[int, int, int] = (240, 240, 240),
    ) -> Image.Image:
        """
        Compose donor regions into a seamless image-space grounding condition.
        """
        tw, th = target_size
        canvas = Image.new("RGB", (tw, th), color=background_color)
        draw = ImageDraw.Draw(canvas)

        layout_items = retrieved_layout.get("layout", [])
        if not layout_items:
            return canvas

        for item in layout_items:
            bbox = item.get("bbox", [0, 0, 1, 1])
            name = item.get("name", "object")
            donor_id = item.get("donor_img_id")

            # Convert normalized [x, y, w, h] to pixel coordinates [x0, y0, x1, y1]
            if max(bbox) <= 1.0:
                x0, y0 = int(bbox[0] * tw), int(bbox[1] * th)
                x1, y1 = int((bbox[0] + bbox[2]) * tw), int((bbox[1] + bbox[3]) * th)
            else:
                x0, y0, x1, y1 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(tw, x1), min(th, y1)

            # Try to crop donor patch from source image if available
            patch_loaded = False
            if self.image_dir and donor_id is not None:
                donor_path = os.path.join(self.image_dir, f"{int(donor_id):012d}.jpg")
                if os.path.exists(donor_path):
                    try:
                        donor_img = Image.open(donor_path).convert("RGB")
                        dw, dh = donor_img.size
                        crop_box = (
                            int(bbox[0] * dw), int(bbox[1] * dh),
                            int((bbox[0] + bbox[2]) * dw), int((bbox[1] + bbox[3]) * dh)
                        )
                        patch = donor_img.crop(crop_box).resize((max(1, x1 - x0), max(1, y1 - y0)), Image.LANCZOS)
                        
                        # Apply feathered alpha mask for smooth compositing
                        mask = Image.new("L", patch.size, color=255)
                        mask = mask.filter(ImageFilter.GaussianBlur(radius=3))
                        canvas.paste(patch, (x0, y0), mask)
                        patch_loaded = True
                    except Exception:
                        pass

            if not patch_loaded:
                # Semantic proxy color box if source image is unavailable
                np.random.seed(abs(hash(name)) % (2**32))
                color = tuple(np.random.randint(80, 220, size=3).tolist())
                draw.rectangle([x0, y0, x1, y1], fill=color, outline=(0, 0, 0), width=2)
                draw.text((x0 + 4, y0 + 4), name, fill=(255, 255, 255))

        return canvas
