"""Generate RealityScan masks and prepare them for COLMAP and GaussianWrapping."""
import argparse
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import tempfile
from xml.etree import ElementTree

from PIL import Image, ImageOps


IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
EXIF_TRANSPOSE = {
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}
BINARY = [0] * 128 + [255] * 128


def windows_path(path):
    return subprocess.check_output(['wslpath', '-w', str(path)], text=True).strip()


def realityscan_executable():
    requested = os.environ.get('REALITYSCAN_EXE')
    if requested:
        return Path(requested).resolve(strict=True)
    epic = Path('/mnt/c/Program Files/Epic Games')
    installs = sorted(epic.glob('RealityScan*/RealityScan.exe'))
    executable = shutil.which('RealityScan.exe') or (installs[-1] if installs else None)
    if executable is None:
        raise FileNotFoundError('RealityScan.exe not found. Set REALITYSCAN_EXE to its WSL path.')
    return Path(executable)


def generate_masks(photos, work):
    executable = realityscan_executable()
    directory = PureWindowsPath(windows_path(photos[0].parent))
    image_list = work/'images.imagelist'
    image_list.write_text(''.join(f'{directory / photo.name}\n' for photo in photos), encoding='utf-8')
    output = work/'export'
    output.mkdir()
    export_format = ElementTree.parse(executable.parent/'masklayer.xml').find('format').attrib['id']
    settings = work/'export.xml'
    settings.write_text(f'<Configuration id="{export_format}"/>\n')
    print(f'RealityScan AI Masking: {len(photos)} image(s)', flush=True)
    # This is the WSL launcher for Windows executables, including on systems
    # where systemd has removed the PE interpreter registration.
    exe = str(executable)
    command = ['/init', exe, exe, '-headless', '-silent', windows_path(work),
               '-set', 'appQuitOnError=true', '-set', 'appCacheImageMetadata=false',
               '-add', windows_path(image_list), '-selectAllImages', '-generateAIMasks',
               '-exportMasks', windows_path(output), windows_path(settings), '-quit']
    log = work/'realityscan.log'
    with log.open('wb') as stream:
        result = subprocess.run(command, cwd=executable.parent, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or not any(output.iterdir()):
        details = log.read_text(errors='replace').splitlines()[-4:]
        raise RuntimeError(f'RealityScan AI mask export failed (exit {result.returncode}).\n'+'\n'.join(details))
    return output


def colmap_size(image):
    return image.size[::-1] if image.getexif().get(274) in EXIF_TRANSPOSE else image.size


def normalize_mask(source, photo, target):
    with Image.open(photo) as image, Image.open(source) as raw_mask:
        mask = ImageOps.exif_transpose(raw_mask)
        transform = EXIF_TRANSPOSE.get(image.getexif().get(274))
        expected = colmap_size(image)
        if mask.size != expected:
            if transform is None or mask.size != image.size:
                raise ValueError(f'{photo.name}: mask size {mask.size}; expected {expected}')
            mask = mask.transpose(transform)
        mask.convert('L').point(BINARY).save(target)


def prepare(dataset):
    photos = sorted(p for p in (dataset/'images').iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
    if not photos:
        raise ValueError(f'No photos in {dataset / "images"}')
    masks = dataset/'masks'
    with tempfile.TemporaryDirectory(prefix='.masks_', dir=dataset) as name:
        work = Path(name)
        exported = generate_masks(photos, work)
        masks.mkdir(exist_ok=True)
        for photo in photos:
            normalize_mask(exported/(photo.name+'.mask.png'), photo, masks/(photo.name+'.png'))
    print(f'Masks generated: {len(photos)} -> {masks}', flush=True)


def undistort(dataset, input_model):
    dense = dataset/'dense'
    with tempfile.TemporaryDirectory(prefix='.masks_', dir=dataset) as name:
        work = Path(name)
        model = work/'sparse'
        model.mkdir()
        subprocess.run(['colmap', 'model_converter', '--input_path', str(input_model),
                        '--output_path', str(model), '--output_type', 'TXT'], check=True)
        image_list = model/'images.txt'
        lines = image_list.read_text().splitlines(keepends=True)
        header = True
        for index, line in enumerate(lines):
            if line.startswith('#') or (header and not line.strip()):
                continue
            if header:
                lines[index] = line.rstrip('\r\n') + '.png\n'
            header = not header
        image_list.write_text(''.join(lines))
        output = work/'undistorted'
        output.mkdir()
        subprocess.run(['colmap', 'image_undistorter', '--image_path', str(dataset/'masks'),
                        '--input_path', str(model), '--output_path', str(output),
                        '--output_type', 'COLMAP'], check=True)

        result = output/'images'
        masks = dense/'masks'
        masks.mkdir(exist_ok=True)
        for photo in (dense/'images').iterdir():
            if not photo.is_file() or photo.suffix.lower() not in IMAGE_TYPES:
                continue
            mask_name = photo.name+'.png'
            with Image.open(result/mask_name) as mask, Image.open(photo) as image:
                if mask.size not in {image.size, colmap_size(image)}:
                    raise ValueError(f'{photo.name}: undistorted mask size {mask.size}; photo size {image.size}')
                mask.convert('L').point(BINARY).save(masks/mask_name)
    print(f'Undistorted masks -> {masks}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-s', type=Path, required=True, help='Dataset directory')
    parser.add_argument('--undistort', action='store_true')
    parser.add_argument('--model', type=Path, help='COLMAP model (default: sparse/0)')
    args = parser.parse_args()
    dataset = args.s.resolve()
    if args.undistort:
        undistort(dataset, args.model or dataset/'sparse/0')
    else:
        prepare(dataset)
