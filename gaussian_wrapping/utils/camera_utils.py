#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from PIL import Image, ImageOps
from pathlib import Path
from typing import List
from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

WARNED = False

def load_camera_image(args, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.width, cam_info.height

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))
    
    # Decode file-backed images locally so full-resolution buffers cannot accumulate.
    image = cam_info.image
    filename = getattr(image, "filename", None)
    with Image.open(filename) if filename else nullcontext(image) as source:
        if source.size != (orig_w, orig_h):
            source = ImageOps.exif_transpose(source)
        if len(source.getbands()) > 3:
            channels = source.split()
            gt_image = torch.cat([PILtoTorch(im, resolution) for im in channels[:3]], dim=0)
            loaded_mask = PILtoTorch(channels[3], resolution)
        else:
            gt_image = PILtoTorch(source, resolution)
            loaded_mask = None

    masks = Path(args.source_path)/'masks'
    if masks.is_dir():
        with Image.open(masks/(Path(cam_info.image_path).name+'.png')) as mask:
            pixels = np.asarray(mask.resize(resolution, Image.Resampling.NEAREST).convert('L'))
            loaded_mask = torch.from_numpy((pixels >= 128).astype(np.uint8))[None]

    return gt_image, loaded_mask


def make_camera(args, index, cam_info, pixels):
    image, mask = pixels
    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                  image=image, gt_alpha_mask=mask,
                  image_name=cam_info.image_name, uid=index, data_device=args.data_device)


def loadCam(args, id, cam_info, resolution_scale):
    return make_camera(args, id, cam_info, load_camera_image(args, cam_info, resolution_scale))


def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    if args.data_device != 'cpu' or len(cam_infos) < 2:
        return [loadCam(args, index, info, resolution_scale) for index, info in enumerate(cam_infos)]
    decode = partial(load_camera_image, args, resolution_scale=resolution_scale)
    with ThreadPoolExecutor(max_workers=4) as workers:
        return [make_camera(args, index, info, pixels)
                for index, (info, pixels) in enumerate(zip(cam_infos, workers.map(decode, cam_infos)))]


def project_foreground(camera, points_cam):
    """Check the mask at camera-space points projected to pixel centers."""
    pixels = points_cam[..., :2] / points_cam[..., 2:].clamp_min(1e-7)
    pixels = pixels*pixels.new_tensor([camera.Fx, camera.Fy])+pixels.new_tensor([camera.Cx, camera.Cy])
    scale = pixels.new_tensor([camera.image_width, camera.image_height])
    grid = (pixels.reshape(1, -1, 1, 2)+0.5)*2/scale-1
    mask = camera.gt_mask.to(device=pixels.device, dtype=pixels.dtype)[None]
    values = torch.nn.functional.grid_sample(mask, grid, mode='nearest', align_corners=False)
    return (points_cam[..., 2] > 0) & (values.reshape(pixels.shape[:-1]) > 0.5)


def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry


def get_cameras_spatial_extent(cameras:List[Camera]):
    cam_centers = torch.cat([camera.camera_center.view(1, 3) for camera in cameras], dim=0)

    avg_cam_center = torch.mean(cam_centers, dim=0, keepdim=True)
    dist = torch.norm(cam_centers - avg_cam_center, dim=1, keepdim=True)

    half_diagonal = torch.max(dist)
    radius = half_diagonal * 1.1

    translate = -avg_cam_center

    return {"translate": translate, "radius": radius, "avg_cam_center": avg_cam_center}


def resize_cameras(
    cameras:List[Camera], 
    new_res:int,
) -> List[Camera]:
    resized_cameras = []
    for cam in cameras:
        height, width = cam.original_image.shape[1:]
        old_res = max(height, width)
        new_height = int(round(height * new_res / old_res))
        new_width = int(round(width * new_res / old_res))
        
        # Resize image
        new_image = torch.nn.functional.interpolate(
            cam.original_image[None], 
            size=(new_height, new_width), 
            mode="bicubic", 
            align_corners=False
        )[0]
        
        # Build new camera
        resized_cam = Camera(
            colmap_id=cam.colmap_id, 
            R=cam.R, 
            T=cam.T, 
            FoVx=cam.FoVx, 
            FoVy=cam.FoVy, 
            image=new_image, 
            gt_alpha_mask=cam.gt_mask,
            image_name=cam.image_name, 
            uid=cam.uid,
            data_device=cam.data_device
        )
        resized_cameras.append(resized_cam)
    
    return resized_cameras