#!/usr/bin/env python3
"""
03_dump_adaclip.py — Run AdaCLIP inference and dump raw anomaly maps/scores
                     in CalZSAD npz format.

Produces per-class npz files matching the AA-CLIP / AnomalyCLIP dump format:
    masks       : (N, 1, H, W) float16  — ground truth masks
    labels      : (N,)         int64    — 0=normal, 1=anomaly
    preds       : (N, H, W)   float16  — anomaly maps (post-Gaussian-filter)
    preds_image : (N,)        float16  — image-level anomaly scores

Usage:
    # Activate calzsad venv first
    source .venv/bin/activate

    # Run all datasets (uses both weights correctly):
    CUDA_VISIBLE_DEVICES=0 python scripts/03_dump_adaclip.py

    # Run single dataset:
    CUDA_VISIBLE_DEVICES=0 python scripts/03_dump_adaclip.py --datasets mvtec
"""
import os
import sys
import argparse
import json
from collections import defaultdict
from itertools import groupby

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

# ── Resolve paths ────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CALZSAD_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

# ── CalZSAD config (load before touching AdaCLIP) ──
sys.path.insert(0, CALZSAD_DIR)
from calzsad.config import load_config

cfg = load_config()
ADACLIP_DIR = cfg['adaclip_repo']
DUMP_OUT = os.path.join(cfg['dump_root'], 'adaclip')
DATA_ROOT = cfg['data_root']

# ── Patch AdaCLIP's config.DATA_ROOT BEFORE any AdaCLIP imports ──────────
# AdaCLIP's dataset modules read DATA_ROOT at module-level (e.g.
# MVTEC_ROOT = os.path.join(DATA_ROOT, 'mvtec_anomaly_detection')).
# We MUST set DATA_ROOT before importing those modules.
sys.path.insert(0, ADACLIP_DIR)
import config as adaclip_config
adaclip_config.DATA_ROOT = DATA_ROOT

# NOW it's safe to import AdaCLIP modules
from method import AdaCLIP_Trainer
from dataset import get_data, dataset_dict
from dataset.base_dataset import BaseDataset

# ── Register medical datasets dynamically ────────────────────────────────
# AdaCLIP doesn't ship loaders for AA-CLIP's medical datasets, but BaseDataset
# + meta.json works for any dataset. We create thin subclasses with the right root.
MEDICAL_DATASETS = {
    'brain':  {'cls_names': ['brain'],  'sub': 'medical/Brain_AD/BraTS2021_slice'},
    'liver':  {'cls_names': ['liver'],  'sub': 'medical/Liver_AD/hist_DIY'},
    'retina': {'cls_names': ['retina'], 'sub': 'medical/Retina_RESC_AD-003/RESC'},
}
for _key, _info in MEDICAL_DATASETS.items():
    _root = os.path.join(DATA_ROOT, cfg['dataset_paths'].get(_key.capitalize(), _info['sub']))
    _cls = _info['cls_names']
    # Factory to capture _cls and _root in closure
    def _make_ds(cls_names=_cls, root=_root):
        class _MedDS(BaseDataset):
            def __init__(self, transform, target_transform, clsnames=cls_names,
                         aug_rate=0.0, root=root, training=True):
                super().__init__(clsnames=clsnames, transform=transform,
                                 target_transform=target_transform,
                                 root=root, aug_rate=aug_rate, training=training)
        return _MedDS
    dataset_dict[_key] = (_cls, _make_ds(), _root)

# ── Register MVTec AD 2 ─────────────────────────────────────────────────
# Class names come from the metadata json written by scripts/26_make_ad2_meta.py,
# so the registry cannot drift from the data on disk.
_AD2_ROOT = os.path.join(DATA_ROOT, cfg['dataset_paths'].get('MVTecAD2', 'mvtec_ad_2'))


def _ad2_classes(root=_AD2_ROOT):
    for fn in ('meta_ad2_testpub.json', 'meta_ad2_calib.json', 'meta.json'):
        p = os.path.join(root, fn)
        if os.path.exists(p):
            with open(p) as f:
                m = json.load(f)
            keys = sorted(m.get('test', m.get('train', {})).keys())
            if keys:
                return keys
    return []


_AD2_CLS = _ad2_classes()
if _AD2_CLS:
    class _AD2DS(BaseDataset):
        def __init__(self, transform, target_transform, clsnames=_AD2_CLS,
                     aug_rate=0.0, root=_AD2_ROOT, training=True):
            super().__init__(clsnames=clsnames, transform=transform,
                             target_transform=target_transform,
                             root=root, aug_rate=aug_rate, training=training)
    dataset_dict['mvtecad2'] = (_AD2_CLS, _AD2DS, _AD2_ROOT)


# ── Weight → dataset mapping ────────────────────────────────────────────
# AdaCLIP rule: don't test on datasets used for training.
# Medical datasets (brain/liver/retina) are NOT in any training set → OK for both.
WEIGHT_CONFIGS = {
    # Weight trained on MVTec+ColonDB → test everything EXCEPT mvtec, colondb
    'pretrained_mvtec_colondb.pth': {
        'test_datasets': ['visa', 'btad', 'mpdd', 'brain', 'liver', 'retina'],
    },
    # Weight trained on VisA+ClinicDB → test mvtec
    'pretrained_visa_clinicdb.pth': {
        # MVTec AD 2 shares no classes with MVTec-AD, but it comes from the same
        # lab and domain, so we deliberately evaluate it with the weight that
        # never saw MVTec at all.
        'test_datasets': ['mvtec', 'mvtecad2'],
    },
}

# Dataset key → CalZSAD dump folder name mapping
DATASET_DUMP_NAMES = {
    'mvtec': 'MVTec',
    'visa': 'VisA',
    'btad': 'BTAD',
    'mpdd': 'MPDD',
    'brain': 'Brain',
    'liver': 'Liver',
    'retina': 'Retina',
    'mvtecad2': 'MVTecAD2',
}


def ensure_medical_meta():
    """Generate meta.json for medical datasets if missing."""
    from calzsad.metadata import generate_meta_json as gen_medical
    for key, info in MEDICAL_DATASETS.items():
        root = os.path.join(DATA_ROOT, cfg['dataset_paths'].get(key.capitalize(), info['sub']))
        meta = os.path.join(root, 'meta.json')
        if not os.path.exists(meta) and os.path.isdir(root):
            print(f'  🔧 Generating meta.json for {key}...')
            gen_medical(root, key)


def build_model(args, device):
    """Build AdaCLIP model from checkpoint."""
    config_path = os.path.join(ADACLIP_DIR, 'model_configs', f'{args.model}.json')
    with open(config_path, 'r') as f:
        model_configs = json.load(f)

    n_layers = model_configs['vision_cfg']['layers']
    substage = n_layers // 4
    features_list = [substage, substage * 2, substage * 3, substage * 4]

    model = AdaCLIP_Trainer(
        backbone=args.model,
        feat_list=features_list,
        input_dim=model_configs['vision_cfg']['width'],
        output_dim=model_configs['embed_dim'],
        learning_rate=0.,
        device=device,
        image_size=args.image_size,
        prompting_depth=args.prompting_depth,
        prompting_length=args.prompting_length,
        prompting_branch=args.prompting_branch,
        prompting_type=args.prompting_type,
        use_hsf=args.use_hsf,
        k_clusters=args.k_clusters,
    ).to(device)

    return model, model_configs


def run_inference_and_dump(model, dataset_key, dump_folder, device, image_size):
    """Run AdaCLIP inference on one dataset, dump per-class npz."""
    # Get dataset
    test_cls_names, test_data, test_data_root = get_data(
        dataset_type_list=dataset_key,
        transform=model.preprocess,
        target_transform=model.transform,
        training=False,
    )

    dataloader = torch.utils.data.DataLoader(
        test_data, batch_size=1, shuffle=False, num_workers=2
    )

    # Collect results grouped by class
    per_class = defaultdict(lambda: {
        'masks': [], 'labels': [], 'preds': [], 'preds_image': []
    })

    model.clip_model.eval()
    print(f'  🔄 Running inference on {dataset_key} ({len(test_data)} images)...')

    with torch.no_grad(), torch.cuda.amp.autocast():
        for items in tqdm(dataloader, desc=f'  {dataset_key}'):
            image = items['img'].to(device)
            cls_name = items['cls_name'][0]  # batch_size=1
            gt_mask = items['img_mask']  # (1, 1, H, W)
            gt_mask[gt_mask > 0.5] = 1
            gt_mask[gt_mask <= 0.5] = 0
            is_anomaly = int(items['anomaly'].item() > 0.5)

            # Forward pass
            anomaly_map, anomaly_score = model.clip_model(
                image, [cls_name], aggregation=True
            )

            anomaly_map = anomaly_map.cpu().numpy()[0]  # (H, W)
            anomaly_score = anomaly_score.cpu().numpy()[0]  # scalar

            # Gaussian smoothing (same as official AdaCLIP)
            anomaly_map = gaussian_filter(anomaly_map, sigma=4)

            per_class[cls_name]['masks'].append(
                gt_mask[0].numpy().astype(np.float16)  # (1, H, W)
            )
            per_class[cls_name]['labels'].append(is_anomaly)
            per_class[cls_name]['preds'].append(
                anomaly_map.astype(np.float16)
            )
            per_class[cls_name]['preds_image'].append(
                np.float16(anomaly_score)
            )

    # Save per-class npz
    os.makedirs(dump_folder, exist_ok=True)
    for cls_name, data in per_class.items():
        out_path = os.path.join(dump_folder, f'{cls_name}_epoch0.npz')
        np.savez_compressed(
            out_path,
            masks=np.stack(data['masks']),           # (N, 1, H, W)
            labels=np.array(data['labels'], dtype=np.int64),  # (N,)
            preds=np.stack(data['preds']),            # (N, H, W)
            preds_image=np.array(data['preds_image'], dtype=np.float16),  # (N,)
        )
        n = len(data['labels'])
        n_anom = sum(data['labels'])
        print(f'  ✅ Saved {out_path} — {n} images ({n_anom} anomaly)')

    return len(test_data)


def main():
    parser = argparse.ArgumentParser('AdaCLIP dump for CalZSAD')
    parser.add_argument('--datasets', nargs='+', default=None,
                        help='Specific datasets to run (e.g., mvtec visa). Default: all available.')
    parser.add_argument('--weights_dir', type=str,
                        default=os.path.join(ADACLIP_DIR, 'weights'),
                        help='Directory containing AdaCLIP weights')

    # AdaCLIP model params (defaults match official)
    parser.add_argument('--meta', type=str, default='meta.json',
                        help="'meta.json' (test pool) or 'meta_calib.json' "
                             "(train-normal calibration pool)")
    parser.add_argument('--dump_root', type=str, default=None,
                        help='override dump root (use dumps_cal for calibration)')
    parser.add_argument('--model', type=str, default='ViT-L-14-336')
    parser.add_argument('--image_size', type=int, default=518)
    parser.add_argument('--prompting_depth', type=int, default=4)
    parser.add_argument('--prompting_length', type=int, default=5)
    parser.add_argument('--prompting_type', type=str, default='SD')
    parser.add_argument('--prompting_branch', type=str, default='VL')
    parser.add_argument('--use_hsf', type=bool, default=True)
    parser.add_argument('--k_clusters', type=int, default=20)
    args = parser.parse_args()

    # Selects which metadata json every AdaCLIP dataset reads; see the
    # ADACLIP_META hook in AdaCLIP/dataset/base_dataset.py.
    os.environ['ADACLIP_META'] = args.meta
    dump_root = (os.path.join(args.dump_root, 'adaclip') if args.dump_root
                 else DUMP_OUT)

    # Generate meta.json for medical datasets if needed
    ensure_medical_meta()

    print(f'📋 AdaCLIP Dump for CalZSAD')
    print(f'   AdaCLIP dir:  {ADACLIP_DIR}')
    print(f'   Data root:    {DATA_ROOT}')
    print(f'   Weights dir:  {args.weights_dir}')
    print(f'   Dump output:  {dump_root}')
    print(f'   Metadata:     {args.meta}')
    print()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'   Device: {device}')
    if device == 'cuda':
        print(f'   GPU: {torch.cuda.get_device_name(0)}')
    print()

    # Check which weights exist
    available_weights = {}
    for weight_name, wconfig in WEIGHT_CONFIGS.items():
        weight_path = os.path.join(args.weights_dir, weight_name)
        if os.path.isfile(weight_path):
            available_weights[weight_name] = {
                'path': weight_path,
                **wconfig,
            }
            print(f'  ✅ Found weight: {weight_name}')
        else:
            print(f'  ❌ Missing weight: {weight_name} (skip associated datasets)')

    if not available_weights:
        print('\n❌ No weights found! Download them first:')
        print('   pretrained_mvtec_colondb.pth → for testing visa, btad, mpdd')
        print('   pretrained_visa_clinicdb.pth → for testing mvtec')
        print(f'   Place in: {args.weights_dir}/')
        sys.exit(1)

    print()

    # Build plan: which dataset with which weight
    plan = []
    for weight_name, winfo in available_weights.items():
        for ds in winfo['test_datasets']:
            if args.datasets and ds not in args.datasets:
                continue
            dump_name = DATASET_DUMP_NAMES.get(ds, ds)
            dump_folder = os.path.join(dump_root, dump_name)
            plan.append({
                'dataset': ds,
                'weight_name': weight_name,
                'weight_path': winfo['path'],
                'dump_folder': dump_folder,
            })

    if not plan:
        print('⚠️  No datasets to process. Check --datasets flag or available weights.')
        sys.exit(0)

    print('📋 Execution plan:')
    for p in plan:
        print(f'   {p["dataset"]:10s} ← {p["weight_name"]}')
    print()

    # Group by weight to avoid reloading model unnecessarily
    plan.sort(key=lambda x: x['weight_name'])

    total_images = 0
    for weight_name, group in groupby(plan, key=lambda x: x['weight_name']):
        group = list(group)
        weight_path = group[0]['weight_path']

        print(f'━━━ Loading model with {weight_name} ━━━')
        model, _ = build_model(args, device)
        model.load(weight_path)
        model.eval()
        print(f'  ✅ Model loaded\n')

        for p in group:
            # Skip if already dumped
            if os.path.exists(p['dump_folder']):
                existing = [f for f in os.listdir(p['dump_folder']) if f.endswith('.npz')]
                if existing:
                    print(f'  ⏭️  {p["dataset"]} already dumped ({len(existing)} npz files)')
                    continue
            try:
                n = run_inference_and_dump(
                    model, p['dataset'], p['dump_folder'], device, args.image_size
                )
                total_images += n
            except Exception as e:
                print(f'  ❌ Error on {p["dataset"]}: {e}')
                import traceback
                traceback.print_exc()
                continue

        # Free GPU memory before loading next weight
        del model
        torch.cuda.empty_cache()

    print(f'\n🎉 Done! Processed {total_images} images total.')
    print(f'   Dumps saved to: {DUMP_OUT}/')


if __name__ == '__main__':
    main()
