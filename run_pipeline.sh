#!/usr/bin/env bash
set -euo pipefail

export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA

FBX_ARGS=(-r "outputs/mesh_ours_2pivots.ply" "$@")
fbx_help=$(python -c 'from export_fbx import parse_args; parse_args()' "${FBX_ARGS[@]}")
if [ -n "$fbx_help" ]; then
  printf '%s\n' "$fbx_help"
  exit 0
fi

export COLMAP_BIN="${COLMAP_BIN:-$HOME/miniforge3/envs/colmap-cuda/bin/colmap}"
if ! command -v "$COLMAP_BIN" >/dev/null; then
  printf 'CUDA COLMAP executable not found: %s\n' "$COLMAP_BIN" >&2
  exit 1
fi

mkdir -p "$DATASET_PATH/sparse" "$DATASET_PATH/dense"

python prepare_masks.py -s "$DATASET_PATH" --raw-orientation

"$COLMAP_BIN" feature_extractor \
  --database_path "$DATASET_PATH/database.db" \
  --image_path "$DATASET_PATH/images" --ImageReader.mask_path "$DATASET_PATH/masks"
"$COLMAP_BIN" exhaustive_matcher \
  --database_path "$DATASET_PATH/database.db"
"$COLMAP_BIN" mapper \
  --database_path "$DATASET_PATH/database.db" \
  --image_path "$DATASET_PATH/images" \
  --output_path "$DATASET_PATH/sparse"
python merge_colmap_models.py -s "$DATASET_PATH"
"$COLMAP_BIN" image_undistorter \
  --image_path "$DATASET_PATH/images" \
  --input_path "$DATASET_PATH/sparse/merged" \
  --output_path "$DATASET_PATH/dense" \
  --output_type COLMAP

python prepare_masks.py -s "$DATASET_PATH" --undistort --model "$DATASET_PATH/sparse/merged"

TRAIN_ARGS=(
  -s "$DATASET_PATH/dense" -m "outputs"
  --rasterizer ours
  --feature_dc_lr 0.0013
  --feature_rest_lr 0.00011
  --data_device cpu
  --N_max_gaussians 1500000
  --densify_until_iter 7000
  --test_iterations -1
)
python gaussian_wrapping/train.py "${TRAIN_ARGS[@]}" \
  -r 4 --iterations 20000 --checkpoint_iterations 20000
python gaussian_wrapping/train.py "${TRAIN_ARGS[@]}" \
  -r 8 --start_checkpoint "outputs/chkpnt20000.pth"

python gaussian_wrapping/pivot_based_mesh_extraction.py \
  -s "$DATASET_PATH/dense" -m "outputs" -r 4 \
  --sdf_mode ours --isosurface_value 0.0 \
  --n_binary_steps 10 --use_valid_mask

python export_fbx.py --dataset "$DATASET_PATH" "${FBX_ARGS[@]}"
