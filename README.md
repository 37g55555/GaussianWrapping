> This repository extends [GaussianWrapping](https://github.com/diego1401/GaussianWrapping) with an automated pipeline from RealityScan AI masks to mesh extraction, and FBX export.
> For the original GaussianWrapping documentation, please refer to the [original GaussianWrapping README](README_GaussianWrapping.md).

## Installation

### COLMAP

```bash
sudo apt update
sudo apt install -y colmap
```

### GaussianWrapping

```bash
git clone --recurse-submodules https://github.com/37g55555/GaussianWrapping
cd GaussianWrapping
conda create -n gaussian_wrapping python=3.9 -y
conda activate gaussian_wrapping

# Set CUDA paths (adjust version as needed)
CUDA_VERSION=12.1 # or 11.8 (12.1 is best for 4090RTX)

export CPATH=/usr/local/cuda-${CUDA_VERSION}/targets/x86_64-linux/include:$CPATH
export LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VERSION}/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
export PATH=/usr/local/cuda-${CUDA_VERSION}/bin:$PATH

python install.py --cuda_version ${CUDA_VERSION}
```

### Blender

```bash
mkdir -p tools

wget https://download.blender.org/release/Blender4.5/blender-4.5.2-linux-x64.tar.xz \
  -O tools/blender.tar.xz

tar -xJf tools/blender.tar.xz -C tools

ln -sT blender-4.5.2-linux-x64 tools/blender

tools/blender/blender --version

```

## Run

Install RealityScan on Windows for automatic AI masking. In WSL, the script
finds RealityScan under `/mnt/c/Program Files/Epic Games` or on `PATH`.
Set `REALITYSCAN_EXE` to its WSL path for a custom installation.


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

export DATASET_PATH=/path/to/dataset
bash run_pipeline.sh
```

At the start of each full run, RealityScan generates masks for every input
photo. The resulting PNGs replace the corresponding files in
`$DATASET_PATH/masks`. Use a fresh COLMAP database when realigning so that
feature extraction uses the new masks. The pipeline stops when COLMAP
cannot merge the registered components.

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
