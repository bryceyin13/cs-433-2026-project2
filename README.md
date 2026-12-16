# Reconstructing Vascular Surfaces from CT Contours

CS-433 Project 2. We reconstruct 3D vascular surfaces from CT contours and compare our model with four image-to-3D baselines on ten held-out VMR cases.

## Setup and data

Run from the repository root on a CUDA machine. Download the source meshes from the [Vascular Model Repository](https://www.vascularmodel.com/dataset.html) and follow the paths in [ct_geometry.json](data/vmr/ct_geometry.json). The [manifest](data/vmr/manifest.json) defines the data split.

```bash
conda create --prefix "$PWD/.conda" python=3.12 pip -y
conda activate "$PWD/.conda"
python -m pip install -r requirements.txt
python -m data.preprocess.prepare --raw-root /path/to/vmr/data
```

Preprocessing writes contours, ground-truth geometry, and 512³ SDFs to `data/vmr/prepared/`.

## Contour model

```bash
torchrun --standalone --nproc-per-node=4 -m main.train
python -m main.inference --checkpoint runs/train/last.pt --model 0001_H_AO_SVD
python -m scripts.exp_eval --checkpoint runs/train/last.pt
```

The [training configuration](main/config.yaml) uses four 80 GB GPUs, a global batch size of 16, and 200,000 updates. Evaluation uses the [fixed case list](data/vmr/exp_cases.json) at SDF resolutions 256³, 512³, and 1024³. The gallery shows 1024³ reconstructions in blue and ground truth in gray.

![Contour reconstructions and ground truth for ten held-out cases](docs/figures/contour-test.png)

## Image-to-3D benchmark

The [bundled views](data/vmr/benchmark_views) are orthographic renders of the VMR ground-truth meshes. The [input plan](data/vmr/benchmark_inputs.json) fixes one shared image per case for the single-view groups and four ordered views for multi-view TRELLIS. All groups use inference seed 42.

Install each model in its own CUDA environment and download its checkpoint.

| Model | Setup | Weights |
| --- | --- | --- |
| TRELLIS | [Source](https://github.com/microsoft/TRELLIS/tree/442aa1e1afb9014e80681d3bf604e8d728a86ee7) | [TRELLIS Image Large](https://huggingface.co/microsoft/TRELLIS-image-large) |
| TRELLIS.2 | [Source](https://github.com/microsoft/TRELLIS.2/tree/75fbf0183001ed9876c8dbb35de6b68552ee08bd) | [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) |
| SAM 3D Objects | [Source](https://github.com/facebookresearch/sam-3d-objects/tree/f91db411c50efee93d8db7aeb323885650f6f722) | [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) |

In the TRELLIS.2 `pipeline.json`, point the decoder reference to the local TRELLIS checkpoint `ckpts/ss_dec_conv3d_16l8_fp16`. Run each command in its model environment.

```bash
python -m scripts.benchmark infer trellis-single --checkpoint /path/to/trellis
python -m scripts.benchmark infer trellis-multi --checkpoint /path/to/trellis
python -m scripts.benchmark infer trellis2 --checkpoint /path/to/trellis2 --trellis2-resolution 1024_cascade
PYTHONPATH="/path/to/sam-3d-objects/notebook${PYTHONPATH:+:$PYTHONPATH}" \
  python -m scripts.benchmark infer sam3d --checkpoint /path/to/sam3d/pipeline.yaml
```

Run evaluation and rendering in the project environment. Baseline evaluation aligns meshes to ground truth by a similarity transform before computing Chamfer and Hausdorff distances. The [benchmark CSV](docs/benchmark-metrics.csv) also reports connected components.

```bash
python -m scripts.benchmark evaluate
python -m pip install 'polyscope==2.6.1' Pillow Matplotlib
python -m scripts.exp_render --benchmark-root runs/vmr-3d-benchmark
python -m scripts.exp_render --export-root runs/exp_eval
```

The renderer uses OpenGL EGL and writes figures to `runs/exp_render/`.

![Ground truth and four image-to-3D baselines for case 0066](docs/figures/benchmark-0066.png)

![Ground truth and four image-to-3D baselines for case 0078](docs/figures/benchmark-0078.png)
