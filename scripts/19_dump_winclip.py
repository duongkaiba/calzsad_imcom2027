#!/usr/bin/env python3
"""
19_dump_winclip.py — Run WinCLIP (training-free, zero-shot) inference and dump
                     anomaly maps/scores in CalZSAD npz format.

WinCLIP needs NO trained checkpoint: it is zero-shot (k_shot=0) and uses only a
frozen pretrained CLIP backbone (ViT-B-16-plus-240 / laion400m_e32) that the
vendored open_clip fork (CLIPAD) auto-downloads (~600MB) on first run.

We do NOT use WinCLIP's own dataset code (folder-glob, mvtec/visa only). Instead
we reuse the AA-CLIP jsonl metadata + configs/paths.yaml so WinCLIP runs on the
same 11 datasets as the other backbones, and we save the same 4-key npz:
    masks       : (N, 1, H, W) float16  — ground-truth masks
    labels      : (N,)         int64    — 0=normal, 1=anomaly
    preds       : (N, H, W)    float16  — anomaly maps
    preds_image : (N,)         float16  — image-level score = max of the map
(WinCLIP's unofficial impl uses max-pool of the pixel map as the image score.)

Usage:
    source .venv/bin/activate
    CUDA_VISIBLE_DEVICES=0 python scripts/19_dump_winclip.py                 # all 11
    CUDA_VISIBLE_DEVICES=0 python scripts/19_dump_winclip.py --datasets MVTec
    python scripts/19_dump_winclip.py --datasets MVTec --classes bottle --limit 8  # smoke test
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CALZSAD_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

sys.path.insert(0, CALZSAD_DIR)
from calzsad.config import load_config

cfg = load_config()
WINCLIP_DIR = cfg['winclip_repo']
AACLIP_DIR = cfg['aaclip_repo']

# WinCLIP package (WinClip/WinCLIP) uses `from . import CLIPAD`
sys.path.insert(0, WINCLIP_DIR)
from WinCLIP.model import WinClipAD

# All 11 datasets: metadata-folder name == dump-folder name == paths.yaml key
DATASETS = ['MVTec', 'VisA', 'BTAD', 'MPDD', 'Brain', 'Liver', 'Retina',
            'Colon_clinicDB', 'Colon_colonDB', 'Colon_cvc300', 'Colon_Kvasir',
            'MVTecAD2']


def read_meta(dataset, meta='full-shot'):
    """Class -> list of {image_path, label, mask_path?} from AA-CLIP jsonl.

    `meta` selects the split: 'full-shot' is the test pool; 'calib-normal' is the
    train-normal calibration pool built by scripts/23_make_calib_meta.py.
    """
    mp = os.path.join(AACLIP_DIR, 'dataset', 'metadata', dataset, meta + '.jsonl')
    if not os.path.exists(mp):
        raise FileNotFoundError('no metadata jsonl: ' + mp)
    by_cls = {}
    for line in open(mp):
        m = json.loads(line)
        by_cls.setdefault(m['class_name'], []).append(m)
    return by_cls


def load_mask(base, mask_path, size):
    m = Image.open(os.path.join(base, mask_path)).convert('L')
    m = m.resize((size, size), Image.NEAREST)
    return (np.array(m) > 0).astype(np.float16)


def build_model(device, out_size, scales):
    model = WinClipAD(
        out_size_h=out_size, out_size_w=out_size, device=device,
        backbone='ViT-B-16-plus-240', pretrained_dataset='laion400m_e32',
        scales=tuple(scales), precision='fp16',
        img_resize=240, img_cropsize=240,
    )
    model.to(device).eval()
    return model


def dump_class(model, base, metas, size, batch_size, device, limit=0):
    """Run WinCLIP on one class; return (masks, labels, preds, preds_image)."""
    if limit:
        metas = metas[:limit]
    imgs, masks, labels = [], [], []
    for m in metas:
        p = os.path.join(base, m['image_path'])
        try:
            img = Image.open(p).convert('RGB')
        except Exception as e:
            print('    skip unreadable', p, e)
            continue
        imgs.append(model.transform(img))
        lbl = int(m['label'])
        labels.append(lbl)
        if lbl and m.get('mask_path'):
            masks.append(load_mask(base, m['mask_path'], size))
        else:
            masks.append(np.zeros((size, size), np.float16))

    preds = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            batch = torch.stack(imgs[i:i + batch_size]).to(device)
            am_list = model(batch)                 # list of (size,size) np arrays
            preds.extend(am_list)

    preds = np.asarray(preds, dtype=np.float16)                     # (N,H,W)
    preds_image = preds.reshape(len(preds), -1).max(1).astype(np.float16)
    masks = np.asarray(masks, dtype=np.float16)[:, None]            # (N,1,H,W)
    labels = np.asarray(labels, dtype=np.int64)
    return masks, labels, preds, preds_image


def main():
    ap = argparse.ArgumentParser(description='WinCLIP dump for CalZSAD')
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--classes', nargs='+', default=None,
                    help='restrict to these class names (smoke test)')
    ap.add_argument('--out_size', type=int, default=256)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--scales', nargs='+', type=int, default=[2, 3])
    ap.add_argument('--limit', type=int, default=0,
                    help='max images per class (smoke test)')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--meta', default='full-shot',
                    help="metadata jsonl basename: 'full-shot' (test pool) or "
                         "'calib-normal' (train-normal calibration pool)")
    ap.add_argument('--dump_root', default=None,
                    help='override dump root (use dumps_cal for calibration)')
    args = ap.parse_args()

    cfg = load_config()
    data_root = cfg['data_root']
    dump_root = args.dump_root or cfg['dump_root']
    dump_out = os.path.join(dump_root, 'winclip')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    datasets = args.datasets or DATASETS

    print(f'WinCLIP dump | device={device} out_size={args.out_size} '
          f'scales={args.scales}')
    print(f'  dump -> {dump_out}')
    model = build_model(device, args.out_size, args.scales)
    print(f'  grid_size={model.grid_size}')

    for ds in datasets:
        base = os.path.join(data_root, cfg['dataset_paths'].get(ds, ds))
        if not os.path.isdir(base):
            print(f'  !! data dir missing for {ds}: {base}')
            continue
        by_cls = read_meta(ds, args.meta)
        out_dir = os.path.join(dump_out, ds)
        os.makedirs(out_dir, exist_ok=True)
        print(f'\n=== {ds} ({len(by_cls)} classes) base={base} ===')
        for cname, metas in by_cls.items():
            if args.classes and cname not in args.classes:
                continue
            out_path = os.path.join(out_dir, f'{cname}_epoch0.npz')
            if os.path.exists(out_path) and not args.overwrite:
                print(f'  skip (exists) {cname}')
                continue
            model.build_text_feature_gallery(cname)
            masks, labels, preds, preds_image = dump_class(
                model, base, metas, args.out_size, args.batch_size, device,
                limit=args.limit)
            np.savez_compressed(out_path, masks=masks, labels=labels,
                                preds=preds, preds_image=preds_image)
            print(f'  saved {cname}: N={len(labels)} pos={int(labels.sum())} '
                  f'map[min/max]={float(preds.min()):.3f}/{float(preds.max()):.3f}')

    print('\nDone. Dumps in', dump_out)


if __name__ == '__main__':
    main()
