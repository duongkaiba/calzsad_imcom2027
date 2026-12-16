#!/usr/bin/env python3
"""
02_dump_anomalyclip.py — Clone AnomalyCLIP, run inference, dump scores.

YES, AnomalyCLIP needs its own source code: this script clones it automatically.
But AnomalyCLIP does NOT read the AA-CLIP data layout. Its Dataset loads
'{data_path}/meta.json' (AnomalyCLIP format), so you must prepare three things
before this script can produce anything:

    1. Source code        -> auto-cloned by clone_repo() below.
    2. A pretrained        -> download from the AnomalyCLIP repo README
       checkpoint             (Google Drive). Put it at the CKPT path printed
       (e.g. epoch_15.pth)    on startup, or set anomalyclip_checkpoint in
                              configs/paths.yaml.
    3. A meta.json per     -> run the matching generator inside the cloned repo,
       dataset root           e.g. `python generate_dataset_json/mvtec.py`
                              (edit the raw data path inside the script first).
                              The meta.json must sit at the data_path root.

Scope: only the 4 industrial datasets (mvtec, visa, mpdd, btad) are wired here,
because AnomalyCLIP ships clean obj-lists and generators for them. Medical and
colon need extra generators and are left out on purpose.

This pipeline cannot be verified end-to-end without the checkpoint, so treat it
as a guided scaffold. Run the AA-CLIP pipeline (scripts 01, 04, 05, 06) first;
add AnomalyCLIP only when you want the second model for the model-agnostic claim.

Usage:
    CUDA_VISIBLE_DEVICES=1 python scripts/02_dump_anomalyclip.py
"""
import os
import sys
import subprocess
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config
from calzsad.metadata import generate_meta_json

cfg = load_config()

# --- CONFIG ---
ANOMALYCLIP_REPO = 'https://github.com/zqhang/AnomalyCLIP.git'
ANOMALYCLIP_DIR = cfg['anomalyclip_repo']
CKPT = os.path.join(cfg.get('anomalyclip_checkpoint',
                             cfg['project_root'] + '/checkpoints/anomalyclip/epoch_15.pth'))
DUMP_OUT = os.path.join(cfg['dump_root'], 'anomalyclip')
DATA_ROOT = cfg['data_root']
IMG_SIZE = 518

# Dataset key → (data_path, dataset_key_for_anomalyclip)
# You may need to adjust these depending on AnomalyCLIP's expected dataset format
DATASETS = {
    'MVTec':          ('MVTec',           'mvtec'),
    'VisA':           ('VisA',            'visa'),
    'BTAD':           ('BTAD',            'btad'),
    'MPDD':           ('MPDD',            'mpdd'),
    'Colon_Kvasir':   ('Colon/Kvasir',    'colon'),
    'Colon_clinicDB': ('Colon/CVC-ClinicDB', 'colon'),
    'Colon_colonDB':  ('Colon/CVC-ColonDB',  'colon'),
    'Colon_cvc300':   ('Colon/CVC-300',      'colon'),
    'Brain':          ('medical/Brain_AD/BraTS2021_slice', 'brain'),
    'Liver':          ('medical/Liver_AD/hist_DIY',        'liver'),
    'Retina':         ('medical/Retina_RESC_AD-003/RESC',  'retina'),
    'MVTecAD2':       ('mvtec_ad_2',       'mvtecad2'),
}


def ensure_meta_json():
    """Auto-generate meta.json for datasets that don't have one yet."""
    import json
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from calzsad.metadata import generate_meta_json as gen_medical

    MEDICAL = {
        'Brain':  ('medical/Brain_AD/BraTS2021_slice', 'brain'),
        'Liver':  ('medical/Liver_AD/hist_DIY',        'liver'),
        'Retina': ('medical/Retina_RESC_AD-003/RESC',  'retina'),
    }
    for name, (sub, cls) in MEDICAL.items():
        root = os.path.join(DATA_ROOT, cfg['dataset_paths'].get(name, sub))
        meta = os.path.join(root, 'meta.json')
        if not os.path.exists(meta) and os.path.isdir(root):
            print(f'  🔧 Generating meta.json for {name}...')
            gen_medical(root, cls)

    # Colon_cvc300: all-anomaly dataset (images/ + masks/)
    cvc300_root = os.path.join(DATA_ROOT, cfg['dataset_paths'].get('Colon_cvc300', 'Colon/CVC-300'))
    cvc300_meta = os.path.join(cvc300_root, 'meta.json')
    if not os.path.exists(cvc300_meta) and os.path.isdir(cvc300_root):
        print(f'  🔧 Generating meta.json for Colon_cvc300...')
        img_dir = os.path.join(cvc300_root, 'images')
        mask_dir = os.path.join(cvc300_root, 'masks')
        entries = []
        for f in sorted(os.listdir(img_dir)):
            if not f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                continue
            ip = os.path.abspath(os.path.join(img_dir, f))
            mp = os.path.join(mask_dir, f)
            mp = os.path.abspath(mp) if os.path.exists(mp) else ''
            entries.append(dict(img_path=ip, mask_path=mp,
                                cls_name='colon', specie_name='', anomaly=1))
        meta = {'train': {'colon': []}, 'test': {'colon': entries}}
        with open(cvc300_meta, 'w') as fout:
            json.dump(meta, fout)
        print(f'    → {len(entries)} entries')


def clone_repo():
    """Clone AnomalyCLIP if not already cloned."""
    if os.path.exists(ANOMALYCLIP_DIR):
        print(f'⏭️  Repo already exists: {ANOMALYCLIP_DIR}')
        return
    print(f'📥 Cloning AnomalyCLIP...')
    subprocess.run(['git', 'clone', ANOMALYCLIP_REPO, ANOMALYCLIP_DIR], check=True)
    # Note: dependencies (open_clip, scipy, sklearn, etc.) are already in the
    # calzsad_experiment venv. If you hit import errors, install via:
    #   uv pip install <package>
    print(f'✅ Cloned to {ANOMALYCLIP_DIR}')


def write_dump_script():
    """Write the dump script into AnomalyCLIP repo."""
    dump_script = os.path.join(ANOMALYCLIP_DIR, 'dump_anomalyclip.py')

    code = '''
import os, argparse, numpy as np, torch
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import AnomalyCLIP_lib
from prompt_ensemble import AnomalyCLIP_PromptLearner
from dataset import Dataset
from utils import get_transform

# Patch generate_class_info for unknown dataset names (medical etc.)
import dataset as _ds_mod
_orig_gcinfo = _ds_mod.generate_class_info
def _safe_gcinfo(name):
    try:
        return _orig_gcinfo(name)
    except (UnboundLocalError, NameError):
        return [name], {name: 0}
_ds_mod.generate_class_info = _safe_gcinfo


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_path', type=str, required=True)
    p.add_argument('--dataset', type=str, required=True)
    p.add_argument('--checkpoint_path', type=str, required=True)
    p.add_argument('--out_dir', type=str, required=True)
    p.add_argument('--image_size', type=int, default=518)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--depth', type=int, default=9)
    p.add_argument('--n_ctx', type=int, default=12)
    p.add_argument('--t_n_ctx', type=int, default=4)
    p.add_argument('--feature_map_layer', type=int, nargs='+', default=[0, 1, 2, 3])
    p.add_argument('--features_list', type=int, nargs='+', default=[6, 12, 18, 24])
    p.add_argument('--sigma', type=int, default=4)
    a = p.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    params = {
        'Prompt_length': a.n_ctx,
        'learnabel_text_embedding_depth': a.depth,
        'learnabel_text_embedding_length': a.t_n_ctx,
    }
    model, _ = AnomalyCLIP_lib.load('ViT-L/14@336px', device=dev, design_details=params)
    model.eval()

    pre, tgt = get_transform(type('o', (), {'image_size': a.image_size})())
    data = Dataset(root=a.data_path, transform=pre, target_transform=tgt, dataset_name=a.dataset)
    loader = torch.utils.data.DataLoader(data, batch_size=a.batch_size, shuffle=False, num_workers=4)

    pl = AnomalyCLIP_PromptLearner(model.to('cpu'), params)
    pl.load_state_dict(torch.load(a.checkpoint_path)['prompt_learner'])
    pl.to(dev)
    model.to(dev)
    model.visual.DAPM_replace(DPAM_layer=20)

    prompts, tok, comp = pl(cls_id=None)
    tf = model.encode_text_learn(prompts, tok, comp).float()
    tf = torch.stack(torch.chunk(tf, dim=0, chunks=2), dim=1)
    tf = tf / tf.norm(dim=-1, keepdim=True)

    R = {}
    pbar = tqdm(loader, desc=f'{a.dataset}', unit='batch')
    for it in pbar:
        img = it['img'].to(dev)
        cls_names = it['cls_name']  # tuple of strings, len = batch_size
        gm = it['img_mask']
        gm[gm > 0.5] = 1
        gm[gm <= 0.5] = 0

        with torch.no_grad():
            imf, patches = model.encode_image(img, a.features_list, DPAM_layer=20)
            imf = imf / imf.norm(dim=-1, keepdim=True)
            # unsqueeze for proper batch matmul: (B,D) -> (B,1,D) @ (1,D,2) = (B,1,2)
            tp = (imf.unsqueeze(1) @ tf.permute(0, 2, 1) / 0.07).softmax(-1)[:, 0, 1]
            amaps = []
            for i, pf in enumerate(patches):
                if i >= a.feature_map_layer[0]:
                    pf = pf / pf.norm(dim=-1, keepdim=True)
                    sim, _ = AnomalyCLIP_lib.compute_similarity(pf, tf[0])
                    sm = AnomalyCLIP_lib.get_similarity_map(sim[:, 1:, :], a.image_size)
                    amaps.append((sm[..., 1] + 1 - sm[..., 0]) / 2.0)
            am = torch.stack(amaps).sum(0)
            am = torch.stack([
                torch.from_numpy(gaussian_filter(x, sigma=a.sigma))
                for x in am.cpu()
            ], 0)

        # Store results per-sample in batch
        batch_masks = gm.cpu().numpy()
        batch_labels = it['anomaly'].cpu().numpy().reshape(-1)
        batch_preds = am.cpu().numpy()
        batch_scores = tp.cpu().numpy().reshape(-1)

        for j in range(len(cls_names)):
            cn = cls_names[j]
            R.setdefault(cn, {'m': [], 'l': [], 'p': [], 's': []})
            R[cn]['m'].append(batch_masks[j:j+1])
            R[cn]['l'].append(batch_labels[j])
            R[cn]['p'].append(batch_preds[j:j+1])
            R[cn]['s'].append(batch_scores[j])

        pbar.set_postfix(cls=cls_names[0], gpu=f'{torch.cuda.memory_allocated()//1024**2}MB')

    od = os.path.join(a.out_dir, a.dataset)
    os.makedirs(od, exist_ok=True)
    for cn, d in R.items():
        np.savez_compressed(
            os.path.join(od, cn + '_epoch0.npz'),
            masks=np.concatenate(d['m'], 0).astype(np.float16),
            labels=np.array(d['l']).astype(np.int64),
            preds=np.concatenate(d['p'], 0).astype(np.float16),
            preds_image=np.array(d['s']).astype(np.float16),
        )
        print('saved', cn)


if __name__ == '__main__':
    main()
'''
    with open(dump_script, 'w') as f:
        f.write(code.strip() + '\n')
    print(f'✅ Wrote {dump_script}')
    return dump_script


def preflight():
    """Check the prerequisites that this script cannot create automatically."""
    ok = True
    if not os.path.exists(CKPT):
        print(f'❌ Checkpoint not found: {CKPT}')
        print('   Download a pretrained AnomalyCLIP weight (see repo README) '
              'or set anomalyclip_checkpoint in configs/paths.yaml.')
        ok = False
    for name, (data_sub, ds_key) in DATASETS.items():
        data_path = os.path.join(DATA_ROOT, cfg['dataset_paths'].get(name, data_sub))
        meta = os.path.join(data_path, _args.meta)
        if not os.path.exists(data_path):
            print(f'⚠️  {name}: data folder missing at {data_path}')
        elif not os.path.exists(meta):
            print(f'⚠️  {name}: {_args.meta} missing. Generate it with '
                  f'`python generate_dataset_json/{ds_key}.py` inside {ANOMALYCLIP_DIR} '
                  f'(point its raw path at {data_path}).')
    return ok


def run_dump(meta='meta.json', dump_out=None, datasets=None):
    """Run dump for each dataset.

    `meta` selects the metadata json inside each data root (see the
    ANOMALYCLIP_META hook in anomalyclip-repo/dataset.py): 'meta.json' is the
    test pool, 'meta_calib.json' the train-normal calibration pool mirrored by
    scripts/23_make_calib_meta.py.
    """
    dump_out = dump_out or DUMP_OUT
    env = dict(os.environ, ANOMALYCLIP_META=meta)
    items = [(k, v) for k, v in DATASETS.items()
             if datasets is None or k in datasets]
    for name, (data_sub, ds_key) in items:
        data_path = os.path.join(DATA_ROOT, cfg['dataset_paths'].get(name, data_sub))
        if not os.path.exists(data_path):
            print(f'⚠️  SKIP {name}: data not found at {data_path}')
            continue
        if not os.path.exists(os.path.join(data_path, meta)):
            print(f'⚠️  SKIP {name}: {meta} not found at {data_path}')
            continue

        print(f'\n{"=" * 60}')
        print(f'📦 DUMP: {name} (key={ds_key})')
        print(f'{"=" * 60}')

        # Skip if already dumped
        out_dir = os.path.join(dump_out, name)
        if os.path.exists(out_dir) and any(f.endswith('.npz') for f in os.listdir(out_dir)):
            print(f'⏭️  {name} already dumped ({len([f for f in os.listdir(out_dir) if f.endswith(".npz")])} npz files)')
            continue

        cmd = [
            sys.executable, 'dump_anomalyclip.py',
            '--data_path', data_path,
            '--dataset', ds_key,
            '--checkpoint_path', CKPT,
            '--out_dir', dump_out,
            '--image_size', str(IMG_SIZE),
        ]
        result = subprocess.run(cmd, cwd=ANOMALYCLIP_DIR, env=env)
        if result.returncode != 0:
            print(f'⚠️  {name} failed')
        else:
            # Rename output folder to match CalZSAD naming convention
            # e.g. dumps/anomalyclip/mvtec -> dumps/anomalyclip/MVTec
            src_dir = os.path.join(dump_out, ds_key)
            dst_dir = os.path.join(dump_out, name)
            if src_dir != dst_dir and os.path.exists(src_dir):
                if os.path.exists(dst_dir):
                    shutil.rmtree(dst_dir)
                os.rename(src_dir, dst_dir)
                print(f'   📁 Renamed {ds_key}/ → {name}/')
            print(f'✅ {name} done')


if __name__ == '__main__':
    import argparse
    _ap = argparse.ArgumentParser('AnomalyCLIP dump for CalZSAD')
    _ap.add_argument('--meta', default='meta.json',
                     help="'meta.json' (test pool) or 'meta_calib.json' "
                          "(train-normal calibration pool)")
    _ap.add_argument('--dump_root', default=None,
                     help='override dump root (use dumps_cal for calibration)')
    _ap.add_argument('--datasets', nargs='+', default=None)
    _args = _ap.parse_args()
    DUMP_TARGET = (os.path.join(_args.dump_root, 'anomalyclip')
                   if _args.dump_root else DUMP_OUT)

    print('📋 AnomalyCLIP Dump Config:')
    print(f'   Repo:       {ANOMALYCLIP_DIR}')
    print(f'   Checkpoint: {CKPT}')
    print(f'   Data root:  {DATA_ROOT}')
    print(f'   Dump out:   {DUMP_OUT}')
    print(f'   GPU:        {os.environ.get("CUDA_VISIBLE_DEVICES", "all")}')
    print()

    clone_repo()
    write_dump_script()
    ensure_meta_json()
    if not preflight():
        print('\n⛔ Missing prerequisites above. Fix them, then rerun. '
              'Nothing was dumped.')
        sys.exit(1)
    run_dump(meta=_args.meta, dump_out=DUMP_TARGET, datasets=_args.datasets)
    print('\n🎉 AnomalyCLIP dump done!')
