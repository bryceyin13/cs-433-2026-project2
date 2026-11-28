# VMR contour reconstruction

A Shape2VecSet model encodes VMR CT contours into a latent set. An SDF decoder reconstructs the surface using Marching Cubes.

## Setup and data

Run from the repository root in an Anaconda shell on a CUDA machine.

```bash
mkdir -p tmp
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp/cache" CUDA_CACHE_PATH="$PWD/tmp/cuda"
export PYTHONDONTWRITEBYTECODE=1
export CONDA_PKGS_DIRS="$PWD/tmp/conda-pkgs"
conda create --prefix "$PWD/.conda" python=3.12 pip -y
conda activate "$PWD/.conda"
python -m pip install -r requirements.txt
python -m data.preprocess.prepare --raw-root /path/to/vmr/data
```

Preparation reads the original VMR meshes using the recorded CT plane geometry. It writes contours, geometry and 512³ SDFs to `data/vmr/prepared/` using the included split. With existing VMR caches, pass `--data-root /path/to/vmr/data` to training and inference. The data root contains the model directories and their `GT_SDF` caches.

## Train

```bash
torchrun --standalone --nproc-per-node=4 -m main.train
```

The `exp` configuration uses four 80 GB GPUs, batch size 16 and 200,000 SDF L1 updates. CSV logs and weights are written under `runs/train/`.

## Inference

```bash
python -m main.inference --checkpoint runs/train/last.pt --model 0001_H_AO_SVD
```

The output directory `runs/inference/0001_H_AO_SVD/full/256/` contains the XYZ SDF grid and PLY meshes in model and world coordinates. Use `--sparse` for every tenth nonempty contour starting at the fifth. The inference entry point also accepts the original DualBrep checkpoint.

Run the frozen full and sparse evaluation with `python -m scripts.exp_eval --checkpoint runs/train/last.pt`.
