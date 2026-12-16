"""
medical_meta.py — Generate a meta.json for the AA-CLIP medical/BMAD-style layout
so that BOTH AnomalyCLIP and AdaCLIP (which are meta.json-driven, same schema)
can dump these datasets.

AA-CLIP medical layout (per dataset root):
    {root}/test/good/img/*.png            normal images (mask optional/absent)
    {root}/test/<Ungood>/img/*.png        anomalous images
    {root}/test/<Ungood>/label/*.png      anomaly masks (same filename as img)

Some roots (Liver, Retina) ship BOTH 'Ungood' and 'ungood' = duplicates; we keep
ONE (prefer 'Ungood') to avoid double-counting. Normal masks are set to "" so the
loaders fall back to an all-zero mask.

meta.json schema (absolute paths work for both repos):
    {"train": {cls: []}, "test": {cls: [ {img_path, mask_path, cls_name,
                                          specie_name, anomaly}, ... ]}}
"""
import os
import glob
import json

_EXTS = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif')


def _list_images(d):
    if not os.path.isdir(d):
        return []
    files = []
    for e in _EXTS:
        files += glob.glob(os.path.join(d, e))
    return sorted(files)


def _img_dir(sub):
    """Images live in {sub}/img if present, else directly in {sub}."""
    cand = os.path.join(sub, 'img')
    return cand if os.path.isdir(cand) else sub


def _find_anomaly_dir(split_dir):
    """Pick a single anomaly folder, case-insensitively (prefer 'Ungood')."""
    subs = [d for d in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, d))]
    for cand in ('Ungood', 'ungood', 'bad', 'anomaly', 'defect'):
        if cand in subs:
            return cand
    # fallback: any dir whose lowercase != 'good'
    for d in subs:
        if d.lower() != 'good':
            return d
    return None


def generate_meta_json(root, cls_name, split='test', verbose=True):
    """Write {root}/meta.json for one medical dataset. Returns (path, n_norm, n_anom)."""
    split_dir = os.path.join(root, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f'no {split}/ under {root}')

    entries = []
    # --- normal ('good') ---
    good_img = _img_dir(os.path.join(split_dir, 'good'))
    norm = _list_images(good_img)
    for ip in norm:
        entries.append(dict(img_path=os.path.abspath(ip), mask_path='',
                            cls_name=cls_name, specie_name='', anomaly=0))

    # --- anomaly ---
    ano_name = _find_anomaly_dir(split_dir)
    n_anom = 0
    if ano_name:
        ano_img = _img_dir(os.path.join(split_dir, ano_name))
        label_dir = os.path.join(split_dir, ano_name, 'label')
        if not os.path.isdir(label_dir):
            label_dir = os.path.join(split_dir, ano_name, 'mask')
        for ip in _list_images(ano_img):
            base = os.path.basename(ip)
            mp = os.path.join(label_dir, base)
            mask = os.path.abspath(mp) if os.path.exists(mp) else ''
            entries.append(dict(img_path=os.path.abspath(ip), mask_path=mask,
                                cls_name=cls_name, specie_name='', anomaly=1))
            n_anom += 1

    meta = {'train': {cls_name: []}, 'test': {cls_name: entries}}
    out = os.path.join(root, 'meta.json')
    with open(out, 'w') as f:
        json.dump(meta, f)
    if verbose:
        print(f'  meta.json: {cls_name:8s} normal={len(norm):5d} anomaly={n_anom:5d} '
              f'(anomaly-dir={ano_name}) -> {out}')
    return out, len(norm), n_anom
