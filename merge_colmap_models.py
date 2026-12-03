#!/usr/bin/env python3
"""Merge connected COLMAP submodels and jointly refine their cameras."""
import argparse
from itertools import combinations
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


COLMAP_BIN = os.environ.get("COLMAP_BIN", "colmap")


def image_names(model):
    with (model/'images.bin').open('rb') as file:
        names = set()
        for _ in range(struct.unpack('<Q', file.read(8))[0]):
            file.seek(64, 1)
            name = bytearray()
            while True:
                char = file.read(1)
                if not char:
                    raise ValueError(f'Incomplete COLMAP model: {model}')
                if char == b'\0':
                    break
                name.extend(char)
            names.add(name.decode('utf-8'))
            file.seek(24*struct.unpack('<Q', file.read(8))[0], 1)
    return names


def merge(dataset):
    sparse = dataset/'sparse'
    models = [(path, image_names(path)) for path in sorted(sparse.iterdir())
              if path.is_dir() and path.name.isdecimal() and (path/'images.bin').is_file()]
    if not models:
        raise ValueError(f'No COLMAP submodels found in {sparse}')
    models.sort(key=lambda item: len(item[1]), reverse=True)
    total = len(set().union(*(names for _, names in models)))
    print(f'COLMAP: {len(models)} model(s), {total} unique registered images.', flush=True)
    output = sparse/'merged'
    with tempfile.TemporaryDirectory(prefix='.merge_', dir=sparse) as name:
        work = Path(name)
        attempt = 0
        while len(models) > 1:
            changed = False
            pairs = sorted(combinations(range(len(models)), 2),
                           key=lambda pair: len(models[pair[0]][1] & models[pair[1]][1]), reverse=True)
            for i, j in pairs:
                current, names = models[i]
                model, other = models[j]
                if other <= names:
                    models.pop(j); changed = True; break
                if names <= other:
                    models.pop(i); changed = True; break
                if len(names & other) < 3:
                    continue
                candidate = work/str(attempt); candidate.mkdir(); attempt += 1
                result = subprocess.run([COLMAP_BIN, 'model_merger', '--input_path1', str(current),
                                         '--input_path2', str(model), '--output_path', str(candidate)])
                if result.returncode == 0 and (candidate/'images.bin').is_file() and (names | other) <= image_names(candidate):
                    models[i] = (candidate, names | other); models.pop(j); changed = True
                    print(f'Merged: {len(names | other)}/{total} images; {len(models)} group(s) remain.', flush=True)
                    break
            if not changed:
                raise ValueError(f'Cannot connect {len(models)} COLMAP groups '
                                 f'({[len(names) for _, names in models]} images). GW was not started.')
        current, names = models[0]
        if current.parent == work:
            refined = work/'refined'
            refined.mkdir()
            subprocess.run([COLMAP_BIN, 'bundle_adjuster', '--input_path', str(current),
                            '--output_path', str(refined)], check=True)
            if image_names(refined) != names:
                raise ValueError('Bundle adjustment changed the set of registered images.')
            current = refined
        output.mkdir(exist_ok=True)
        for name in ('cameras.bin', 'images.bin', 'points3D.bin'):
            shutil.copy2(current/name, output/name)
    print(f'COLMAP merged model: {len(names)} images -> {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-s', type=Path, required=True, help='Dataset containing sparse/0...n.')
    merge(parser.parse_args().s.resolve())
