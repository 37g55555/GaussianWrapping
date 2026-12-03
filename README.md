> This repository extends [GaussianWrapping](https://github.com/diego1401/GaussianWrapping) with an automated pipeline from RealityScan AI masks to mesh extraction, and FBX export.
> For the original GaussianWrapping documentation, please refer to the [original GaussianWrapping README](README_GaussianWrapping.md).

## Installation

Use Windows with x86-64 WSL 2, an [NVIDIA Windows driver with WSL CUDA support](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), and Conda. Run the commands below in WSL.

### GaussianWrapping

Install the [WSL CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) for the version selected below.

```bash
git clone --recurse-submodules https://github.com/37g55555/GaussianWrapping
cd GaussianWrapping
conda create -n gaussian_wrapping python=3.9 -y
conda activate gaussian_wrapping

# Set CUDA paths (adjust version as needed)
CUDA_VERSION=12.1 # or 11.8

export CPATH=/usr/local/cuda-${CUDA_VERSION}/targets/x86_64-linux/include:$CPATH
export LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VERSION}/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
export PATH=/usr/local/cuda-${CUDA_VERSION}/bin:$PATH

python install.py --cuda_version ${CUDA_VERSION}
```

### CUDA COLMAP

Check that `nvidia-smi` in WSL reports CUDA 12.9 or newer. The Conda environment supplies the COLMAP runtime separately from the toolkit used above to build GaussianWrapping.

```bash
conda create -y -n colmap-cuda --override-channels -c conda-forge \
  'colmap=3.8=gpuhf37bfbc_130' 'cuda-version=12.9'
export COLMAP_BIN="$(conda run -n colmap-cuda printenv CONDA_PREFIX)/bin/colmap"
"$COLMAP_BIN" -h
```

The banner should show `COLMAP 3.8` and `with CUDA`. If Conda reports an older `__cuda` value after the driver check succeeds, prefix the create command with `CONDA_OVERRIDE_CUDA=12.9`. For a custom install, set `COLMAP_BIN` to the absolute WSL path of the CUDA COLMAP executable.

### RealityScan

Install [RealityScan](https://www.realityscan.com/download) on Windows. The script finds `RealityScan.exe` under `/mnt/c/Program Files/Epic Games/RealityScan*/` or on `PATH`. For a custom install, set its WSL path.

```bash
export REALITYSCAN_EXE="/mnt/c/Program Files/Epic Games/RealityScan_2.2/RealityScan.exe"
```

### Blender

The exporter looks for `tools/blender/blender`, `tools/blender/blender.exe`, or `blender` on WSL's `PATH`. To use a Windows install, link its directory from the repo root.

```bash
mkdir -p tools
ln -sT "/mnt/c/Program Files/Blender Foundation/Blender 5.2" tools/blender
```

Or install the Linux build in WSL.

```bash
mkdir -p tools
wget -O tools/blender.tar.xz https://download.blender.org/release/Blender4.5/blender-4.5.2-linux-x64.tar.xz
tar -xJf tools/blender.tar.xz -C tools
ln -sT blender-4.5.2-linux-x64 tools/blender
tools/blender/blender --version
```

## Run

Assuming you stored the images of your project in the following structure:

```bash
/path/to/dataset/...
+── images
│   +── image1.jpg
│   +── image2.jpg
│   +── ...
│   +── imageN.jpg
```

```bash
cd GaussianWrapping
conda activate gaussian_wrapping

export COLMAP_BIN="$(conda run -n colmap-cuda printenv CONDA_PREFIX)/bin/colmap"
export DATASET_PATH=/path/to/dataset
bash run_pipeline.sh
```

At the start of each full run, RealityScan generates masks for every input
photo. The resulting PNGs replace the corresponding files in
`$DATASET_PATH/masks`. Use a fresh `database.db` when realigning, and fresh
`sparse/` and `dense/` folders when switching COLMAP builds. In a new shell,
re-export `REALITYSCAN_EXE` if using a custom path. The pipeline stops when
COLMAP cannot merge the registered components.

The pipeline exports `outputs/mesh_ours_2pivots_repaired.fbx`
with vertex colors and defaults to Z up and Y forward. Use the export
flags to change the FBX axes.

```bash
bash run_pipeline.sh --axis-up Y --axis-forward=-Z
```

Ground placement uses the first 10 original photos in natural filename order
as the upright reference by default. At least two photos in the range must
be registered. The contact plane is aligned to the FBX up axis at height zero
without changing the shape. Use a different inclusive photo range as needed.

```bash
bash run_pipeline.sh --upright-images 18 35
```

Export an existing mesh with the same options. Add `--dataset "$DATASET_PATH"`
to apply automatic ground placement in a standalone export:

```bash
python export_fbx.py -r outputs/mesh_ours_2pivots.ply
```
