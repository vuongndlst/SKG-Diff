from setuptools import setup, find_packages

setup(
    name="skg_diff",
    version="1.0.0",
    description="SKG-Diff: Training-Free Scene Graph Grounding via Spatial Knowledge Graph Retrieval for Diffusion Generation",
    author="SKG-Diff Authors",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "diffusers>=0.30.0",
        "transformers>=4.40.0",
        "accelerate>=0.28.0",
        "safetensors>=0.4.0",
        "pillow>=9.5.0",
        "numpy>=1.23.0",
        "scipy>=1.10.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "orjson>=3.9.0",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
    ],
)
