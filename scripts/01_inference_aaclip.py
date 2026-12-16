#!/usr/bin/env python3
"""
01_inference_aaclip.py — Run AA-CLIP zero-shot inference on all datasets.

Prerequisite: trained checkpoint (text_adapter.pth + image_adapter.pth)
Usage:
    CUDA_VISIBLE_DEVICES=1 python scripts/01_inference_aaclip.py
"""
import os
import sys
import argparse
import glob
import shutil
import subprocess
import urllib.request
import yaml

# --- Add parent to path for lib imports ---
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config

cfg = load_config()

AACLIP_DIR = cfg['aaclip_repo']
CKPT_DIR = cfg['aaclip_checkpoint']
DUMP_OUT = os.path.join(cfg['dump_root'], 'aaclip')
DATA_ROOT = cfg['data_root']

DATASETS = ['VisA', 'MVTec', 'BTAD', 'MPDD',
            'Brain', 'Liver', 'Retina',
            'Colon_clinicDB', 'Colon_colonDB', 'Colon_cvc300', 'Colon_Kvasir',
            'MVTecAD2']

# Inference settings
IMG_SIZE = 518
BATCH = 16       # RTX 5090 32GB can handle 16+; lower to 1-2 for medical if OOM
SEED = 111
TEXT_ADAPT_UNTIL = 3
IMAGE_ADAPT_UNTIL = 6
TEXT_ADAPT_WEIGHT = 0.1
IMAGE_ADAPT_WEIGHT = 0.1


CLIP_WEIGHT_URL = ('https://openaipublic.azureedge.net/clip/models/'
                   '3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/'
                   'ViT-L-14-336px.pt')


def ensure_prereqs():
    """Make sure the CLIP backbone weight and a glob-matching image adapter exist.

    test.py needs model/ViT-L-14-336px.pt (require_pretrained=True) and an
    image_adapter_*.pth (note the underscore). A checkpoint named plain
    image_adapter.pth does NOT match that glob, so we copy it to a numbered name.
    """
    # 1. CLIP backbone weight (~890MB expected)
    weight = os.path.join(AACLIP_DIR, 'model', 'ViT-L-14-336px.pt')
    EXPECTED_MIN_SIZE = 800_000_000  # ~890MB, reject anything < 800MB

    need_download = False
    if not os.path.exists(weight):
        need_download = True
        print(f'CLIP weight missing.')
    elif os.path.getsize(weight) < EXPECTED_MIN_SIZE:
        actual = os.path.getsize(weight) / 1e6
        print(f'⚠️  CLIP weight corrupted ({actual:.0f}MB < 800MB). Removing...')
        os.remove(weight)
        need_download = True

    if need_download:
        os.makedirs(os.path.dirname(weight), exist_ok=True)
        print(f'📥 Downloading ViT-L-14-336px.pt (~890MB, once)...')
        urllib.request.urlretrieve(CLIP_WEIGHT_URL, weight)
        size = os.path.getsize(weight)
        if size < EXPECTED_MIN_SIZE:
            raise RuntimeError(
                f'Download failed: got {size/1e6:.0f}MB, expected ~890MB. '
                f'Try manually: wget -O {weight} "{CLIP_WEIGHT_URL}"')

    print(f'✅ CLIP weight: {weight} ({os.path.getsize(weight) / 1e6:.0f} MB)')

    # 2. text adapter must be present
    if not os.path.exists(os.path.join(CKPT_DIR, 'text_adapter.pth')):
        raise FileNotFoundError(f'text_adapter.pth not found in {CKPT_DIR}')

    # 3. image adapter must match test.py glob "image_adapter_*.pth"
    matches = glob.glob(os.path.join(CKPT_DIR, 'image_adapter_*.pth'))
    if not matches:
        plain = os.path.join(CKPT_DIR, 'image_adapter.pth')
        if not os.path.exists(plain):
            raise FileNotFoundError(
                f'No image_adapter_*.pth nor image_adapter.pth in {CKPT_DIR}')
        target = os.path.join(CKPT_DIR, 'image_adapter_20.pth')
        shutil.copy(plain, target)
        print(f'✅ Created {os.path.basename(target)} from image_adapter.pth '
              f'(to match test.py glob)')
    else:
        print(f'✅ image adapter: {[os.path.basename(m) for m in matches]}')


def write_aaclip_config():
    """Write config.yaml for AA-CLIP with correct server dataset paths."""
    config = {
        'paths': {
            'base_path': DATA_ROOT,
            'datasets': cfg['dataset_paths'],
        }
    }
    config_path = os.path.join(AACLIP_DIR, 'config.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(config, f, allow_unicode=True)
    print(f'✅ Wrote {config_path}')


def run_inference(datasets=None, meta='full-shot', save_path=None):
    """Run test.py for each dataset.

    `meta` picks the metadata jsonl the test stage reads (see the
    AACLIP_TEST_META hook in AA-CLIP/dataset/__init__.py): 'full-shot' is the
    test pool, 'calib-normal' the train-normal calibration pool.
    `save_path` must hold the adapters and receives pred_cache/; use a separate
    directory for the calibration run so the two caches never mix.
    """
    targets = datasets or DATASETS
    save_path = save_path or CKPT_DIR
    env = dict(os.environ, AACLIP_TEST_META=meta)
    for ds in targets:
        print(f'\n{"=" * 60}')
        print(f'🔍 INFERENCE: {ds}')
        print(f'{"=" * 60}')

        cmd = [
            sys.executable, 'test.py',
            '--dataset', ds,
            '--save_path', save_path,
            '--img_size', str(IMG_SIZE),
            '--text_adapt_until', str(TEXT_ADAPT_UNTIL),
            '--image_adapt_until', str(IMAGE_ADAPT_UNTIL),
            '--text_adapt_weight', str(TEXT_ADAPT_WEIGHT),
            '--image_adapt_weight', str(IMAGE_ADAPT_WEIGHT),
            '--batch_size', str(BATCH),
            '--seed', str(SEED),
        ]

        result = subprocess.run(cmd, cwd=AACLIP_DIR, env=env)
        if result.returncode != 0:
            print(f'⚠️  {ds} failed with exit code {result.returncode}')
        else:
            print(f'✅ {ds} done')


def make_save_path(meta):
    """A save_path per metadata file: symlinked adapters + its own pred_cache.

    test.py caches predictions under <save_path>/pred_cache/<dataset> and reuses
    the cache if present, so two different metadata files (a test pool and a
    calibration pool) MUST NOT share a save_path or the second run would silently
    return the first run's predictions.
    """
    d = os.path.join(cfg['project_root'], 'calzsad_experiment',
                     'checkpoints', 'aaclip_cache_' + meta)
    os.makedirs(os.path.join(d, 'pred_cache'), exist_ok=True)
    for f in os.listdir(CKPT_DIR):
        if f.endswith('.pth'):
            link = os.path.join(d, f)
            if not os.path.exists(link):
                os.symlink(os.path.join(CKPT_DIR, f), link)
    print(f'✅ save_path for meta={meta}: {d}')
    return d


def collect_dumps(save_path=None, dump_out=None):
    """Copy pred_cache from the run's save_path into the dump tree."""
    save_path = save_path or CKPT_DIR
    dump_out = dump_out or DUMP_OUT
    src = os.path.join(save_path, 'pred_cache')
    if not os.path.exists(src):
        print(f'❌ pred_cache not found at {src}')
        return
    # Merge per dataset. Wiping `dump_out` first would delete every dataset that
    # this particular run did not produce, so a single-dataset run would destroy
    # the rest of the dump tree.
    os.makedirs(dump_out, exist_ok=True)
    for ds in sorted(os.listdir(src)):
        s_ds = os.path.join(src, ds)
        if not os.path.isdir(s_ds):
            continue
        d_ds = os.path.join(dump_out, ds)
        os.makedirs(d_ds, exist_ok=True)
        for f in os.listdir(s_ds):
            shutil.copy2(os.path.join(s_ds, f), os.path.join(d_ds, f))
        print(f'   merged {ds} ({len(os.listdir(s_ds))} files)')
    print(f'✅ Dumps merged into {dump_out}')

    # Show summary
    for ds in sorted(os.listdir(dump_out)):
        ds_path = os.path.join(dump_out, ds)
        if os.path.isdir(ds_path):
            npz_files = [f for f in os.listdir(ds_path) if f.endswith('.npz')]
            print(f'   {ds}: {len(npz_files)} classes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AA-CLIP inference')
    parser.add_argument('--datasets', nargs='+', default=None,
                        help='Specific datasets to run (default: all 11)')
    parser.add_argument('--meta', default='full-shot',
                        help="'full-shot' (test pool) or 'calib-normal' "
                             "(train-normal calibration pool)")
    parser.add_argument('--dump_root', default=None,
                        help='override dump root (use dumps_cal for calibration)')
    args = parser.parse_args()

    # metadata choice and dump destination are independent: --meta selects the
    # image list, --dump_root selects where the npz files land.
    SAVE_PATH = CKPT_DIR if args.meta == 'full-shot' else make_save_path(args.meta)
    DUMP_TARGET = (os.path.join(args.dump_root, 'aaclip') if args.dump_root
                   else DUMP_OUT)

    print('📋 Config:')
    print(f'   AACLIP repo:  {AACLIP_DIR}')
    print(f'   Checkpoint:   {CKPT_DIR}')
    print(f'   Data root:    {DATA_ROOT}')
    print(f'   Dump output:  {DUMP_OUT}')
    print(f'   GPU:          {os.environ.get("CUDA_VISIBLE_DEVICES", "all")}')
    if args.datasets:
        print(f'   Datasets:     {args.datasets}')
    print()

    ensure_prereqs()
    write_aaclip_config()
    run_inference(datasets=args.datasets, meta=args.meta, save_path=SAVE_PATH)
    collect_dumps(save_path=SAVE_PATH, dump_out=DUMP_TARGET)
    print('\n🎉 All done!')
