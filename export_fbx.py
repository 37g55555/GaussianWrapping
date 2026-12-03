"""Export a PLY as an FBX, with Z up and Y forward by default."""
import argparse
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def camera_up(dataset, interval):
    import numpy as np

    from prepare_masks import IMAGE_TYPES

    def natural_name(path):
        return [int(part) if part.isdigit() else part for part in re.split(r'(\d+)', path.name.casefold())]

    photos = sorted((p for p in (dataset/'images').iterdir()
                     if p.is_file() and p.suffix.lower() in IMAGE_TYPES), key=natural_name)
    first, last = interval
    selected = {p.name for p in photos[first-1:last]}
    loader_path = Path(__file__).parent/'gaussian_wrapping/scene/colmap_loader.py'
    spec = importlib.util.spec_from_file_location('gw_colmap_loader', loader_path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    registered = loader.read_extrinsics_binary(dataset/'dense/sparse/images.bin', load_points2D=False)
    rotations = np.array([im.qvec2rotmat() for im in registered.values() if im.name in selected])
    if len(rotations) < 2:
        raise ValueError(f'Only {len(rotations)} registered upright photo(s) in {first}–{last}. '
                         'Choose a range with at least two registered photos using --upright-images.')

    # In upright views the image-right axes are horizontal. Image up sets
    # the sign and gives a weak prior when the cameras cover a narrow arc.
    right = rotations[:, 0]
    image_up = -rotations[:, 1].mean(axis=0)
    if np.linalg.norm(image_up) < .45:
        raise ValueError('The selected cameras disagree on up. Use an upright-only photo range.')
    image_up /= np.linalg.norm(image_up)
    covariance = right.T@right/len(right)
    values, directions = np.linalg.eigh(covariance)
    if values[1] < .02:
        strength = .02-values[1]
        _, directions = np.linalg.eigh(covariance-strength*np.outer(image_up, image_up))
    up = directions[:, 0]
    return up * (1 if up@image_up >= 0 else -1), len(rotations)


def contact_plane(vertices, faces, up):
    import numpy as np

    x = np.eye(3)[np.argmin(np.abs(up))]
    x = np.cross(up, x)
    x /= np.linalg.norm(x)
    basis = np.column_stack((x, np.cross(up, x), up))
    origin = np.median(vertices, axis=0)
    xyz = (vertices-origin)@basis
    low, high = np.quantile(xyz, [.01, .99], axis=0)
    size = np.linalg.norm(high-low)
    if size <= 0:
        raise ValueError('The mesh has no measurable extent.')
    tolerance = .0025*size
    # Search below the main body even when camera up is slightly tilted.
    lower = xyz[:, 2] <= low[2] + .20*size
    horizontal_span = np.maximum(high[:2]-low[:2], tolerance)
    cell = np.floor(48*(xyz[:, :2]-low[:2])/horizontal_span).clip(0, 47).astype(int)
    cell_id = 48*cell[:, 0]+cell[:, 1]

    def lowest_per_cell(ids):
        order = ids[np.argsort(xyz[ids, 2])]
        return order[np.unique(cell_id[order], return_index=True)[1]]

    envelope = lowest_per_cell(np.flatnonzero(lower))
    # For open meshes, give genuine boundary edges a vote alongside the
    # lower envelope. Faces incident to a low edge all enter the count.
    local_faces = faces[lower[faces].any(axis=1)]
    edges = np.sort(local_faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    keys, count = np.unique(edges[:, 0].astype(np.int64)*len(xyz)+edges[:, 1], return_counts=True)
    boundary = keys[count == 1]
    rim = np.unique(np.r_[boundary//len(xyz), boundary%len(xyz)])
    rim = lowest_per_cell(rim[lower[rim]])
    ids = np.union1d(envelope, rim)
    if len(ids) < 3:
        raise ValueError('Too few points to identify a contact plane.')
    points = xyz[ids]
    weights = np.where(np.isin(ids, rim), 4., 1.)

    rng = np.random.default_rng(0)
    indices = rng.choice(len(points), (800, 3), p=weights/weights.sum())
    triangles = points[indices]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normal_ok = np.abs(normals[:, 2]) > .80*lengths
    normals = normals[normal_ok]/lengths[normal_ok, None]
    normals *= np.where(normals[:, 2] < 0, -1, 1)[:, None]
    offsets = -np.einsum('ij,ij->i', normals, triangles[normal_ok, 0])
    residuals = points@normals.T + offsets
    inliers = np.abs(residuals) <= tolerance
    # A contact plane should leave nearly all lower-envelope points above it.
    valid = ((residuals < -tolerance).sum(axis=0) <= max(1, .06*len(points)))
    score = inliers.T@weights
    score[~valid] = 0
    if not len(score) or score.max() < max(3, .045*weights.sum()):
        raise ValueError('No stable contact plane found. Check the upright photo range and the mesh underside.')
    best = np.argmax(score)
    contact = inliers[:, best]
    center = np.average(points[contact], axis=0, weights=weights[contact])
    centered = (points[contact]-center)*np.sqrt(weights[contact, None])
    _, spread, vectors = np.linalg.svd(centered, full_matrices=False)
    if len(spread) < 3 or spread[1] < 2*tolerance:
        raise ValueError('The detected contact points do not span a plane.')
    normal = vectors[-1]
    if normal[2] < 0:
        normal = -normal
    # Only points consistent with the fitted plane can determine its contact
    # height. A disconnected speck cannot move the whole model.
    normal = basis @ normal
    measured = vertices[ids[contact]] @ normal
    return [*normal, -float(measured.min())], int(contact.sum())


def estimate_ground(source, dataset, interval):
    import trimesh

    up, views = camera_up(dataset, interval)
    mesh = trimesh.load_mesh(source, process=False)
    plane, contacts = contact_plane(mesh.vertices, mesh.faces, up)
    print(f'Ground placement: {views} registered upright photos, {contacts} contact samples.', flush=True)
    return plane


def blender_export(axis_up, axis_forward, source, output, *plane):
    import bpy
    from mathutils import Matrix, Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.ply_import(filepath=source, import_colors='SRGB', forward_axis='Y', up_axis='Z')
    obj = bpy.context.view_layer.objects.active
    if plane:
        nx, ny, nz, offset = map(float, plane)
        normal = Vector((nx, ny, nz))
        rotation = normal.rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4()
        translation = Matrix.Translation((0, 0, offset))
        obj.data.transform(translation @ rotation @ obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)

    obj.data.polygons.foreach_set('use_smooth', [True]*len(obj.data.polygons))
    obj.data.set_sharp_from_angle(angle=.7853981633974483)
    bpy.ops.export_scene.fbx(filepath=output, use_selection=True, object_types={'MESH'},
                             colors_type='SRGB', axis_forward=axis_forward, axis_up=axis_up,
                             bake_anim=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-r', type=Path, required=True, help='Input triangle PLY')
    parser.add_argument('-m', type=Path, help='Output folder')
    parser.add_argument('--dataset', type=Path, help='Dataset with original images and registered cameras for ground placement')
    parser.add_argument('--upright-images', nargs=2, type=int, metavar=('FIRST', 'LAST'),
                        help='Inclusive, 1-based upright photo range in filename order (default: 1 10)')
    axes = ('X', 'Y', 'Z', '-X', '-Y', '-Z')
    parser.add_argument('--axis-up', type=str.upper, choices=axes, default='Z', help='Up axis (default: Z)')
    parser.add_argument('--axis-forward', type=str.upper, choices=axes, default='Y', help='Forward axis (default: Y)')
    args = parser.parse_args()
    if args.axis_up[-1] == args.axis_forward[-1]:
        parser.error('Up and forward axes must be perpendicular.')
    if args.upright_images:
        first, last = args.upright_images
        if first < 1 or last < first:
            parser.error('Upright photo range must satisfy 1 <= FIRST <= LAST.')
    return args


def main():
    args = parse_args()
    if args.upright_images and args.dataset is None:
        raise ValueError('--upright-images requires --dataset for standalone FBX export.')
    source = args.r.resolve(strict=True)
    out_dir = (args.m or source.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir/(source.stem+'_repaired.fbx')
    tools = Path(__file__).resolve().parent/'tools/blender'
    blender = next((str(p) for p in (tools/'blender', tools/'blender.exe') if p.is_file()), None) or shutil.which('blender')
    if blender is None:
        raise FileNotFoundError('Blender not found in PATH or tools/blender.')

    plane = estimate_ground(source, args.dataset.resolve(), args.upright_images or (1, 10)) if args.dataset else ()
    with tempfile.TemporaryDirectory(prefix='.fbx_', dir=out_dir) as name:
        draft = Path(name)/'mesh.fbx'
        paths = [Path(__file__).resolve(), source, draft]
        command = [blender]
        if blender.lower().endswith('.exe') and sys.platform == 'linux':
            command = ['/init', blender, blender]
            paths = [subprocess.check_output(['wslpath', '-w', str(path)], text=True).strip() for path in paths]
        script, mesh, destination = map(str, paths)
        subprocess.run([*command, '-b', '-t', '8', '--python-exit-code', '1', '--python', script,
                        '--', '--blender-export', args.axis_up, args.axis_forward, mesh, destination,
                        *map(str, plane)], check=True)
        draft.replace(output)
    print('Saved:', output, flush=True)


if __name__ == '__main__':
    if '--blender-export' in sys.argv:
        blender_export(*sys.argv[sys.argv.index('--blender-export')+1:])
    else:
        main()
