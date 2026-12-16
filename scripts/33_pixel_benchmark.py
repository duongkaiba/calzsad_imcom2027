#!/usr/bin/env python3
"""
33_pixel_benchmark.py — pixel-level ranking metrics, as benchmark context only.

CAL-ZSAD is image-level operational calibration and does not touch the anomaly
map, so every number here is **invariant to the calibration**: it is a property
of the frozen detector, reported so the four detectors can be placed against the
existing literature. Nothing in this file is a result of the method, and there is
deliberately no pixel-level operating point, no pixel FPR and no Dice: this
submission does not calibrate a pixel threshold, because the image-level
conformal construction does not transfer to pixels (pixels within one image are
not independent calibration samples).

Computed on the corrected protocol, i.e. the FULL test split with nothing carved
out for calibration, which is why these can differ from numbers produced when
K normals were still being removed from the test pool.

Usage:
    python scripts/33_pixel_benchmark.py
    python scripts/33_pixel_benchmark.py --models winclip --datasets MVTec
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config
from calzsad.data import list_datasets, unique_datasets, load_classes
from calzsad.metrics import pixel_metrics, aupro, aupimo, image_metrics

MODELS = ['winclip', 'anomalyclip', 'adaclip', 'aaclip']


def main():
    ap = argparse.ArgumentParser(description='Pixel-level benchmark context')
    ap.add_argument('--models', nargs='+', default=MODELS)
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--exclude', nargs='*', default=['VisA'],
                    help='VisA is a source domain for some detectors')
    args = ap.parse_args()

    cfg = load_config()
    rows = []
    for m in args.models:
        dump_dir = os.path.join(cfg['dump_root'], m)
        if not os.path.isdir(dump_dir):
            continue
        targets = args.datasets or [
            d for d in unique_datasets(list_datasets(dump_dir))
            if d not in set(args.exclude)]
        for ds in targets:
            try:
                classes = load_classes(dump_dir, ds, epoch=cfg.get('epoch'))
            except FileNotFoundError:
                continue
            for c in classes:
                if c['masks'].sum() == 0:
                    # no pixel ground truth for this class; an image-only
                    # dataset is not a pixel-metric failure, so skip quietly
                    continue
                t0 = time.time()
                px = pixel_metrics(c['maps'], c['masks'])
                im = image_metrics(c['img_score'].astype(np.float32),
                                   c['img_label'])
                rows.append(dict(
                    detector=m, dataset=ds, class_name=c['class_name'],
                    n_images=len(c['img_label']),
                    image_auroc=im['auroc'], image_ap=im['ap'],
                    pixel_auroc=px['auroc'], pixel_ap=px['ap'],
                    aupro=aupro(c['maps'], c['masks']),
                    aupimo=aupimo(c['maps'], c['masks'], c['img_label']),
                    secs=round(time.time() - t0, 1)))
            print('  done %-12s %s (%d classes)' % (m, ds, len(classes)))

    if not rows:
        print('no class with pixel ground truth found')
        return
    d = pd.DataFrame(rows)
    rd = cfg['results_dir']
    os.makedirs(rd, exist_ok=True)
    d.to_csv(os.path.join(rd, 'pixel_benchmark_perclass.csv'), index=False)

    COLS = ['image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap',
            'aupro', 'aupimo']
    ad2 = d.dataset == 'MVTecAD2'

    def summarise(sub, label):
        if not len(sub):
            return None
        g = sub.groupby('detector')[COLS].mean() * 100
        g['classes'] = sub.groupby('detector').class_name.count()
        print('\n== %s (macro over classes) ==' % label)
        print(g.round(1).to_string())
        return g

    g_main = summarise(d[~ad2], 'six target datasets')
    g_ad2 = summarise(d[ad2], 'MVTec AD 2')
    if g_main is not None:
        out = g_main.reset_index()
        out.insert(1, 'group', 'six target datasets')
        if g_ad2 is not None:
            a = g_ad2.reset_index()
            a.insert(1, 'group', 'MVTecAD2')
            out = pd.concat([out, a], ignore_index=True)
        out.round(2).to_csv(os.path.join(rd, 'pixel_benchmark.csv'), index=False)

    sub = d[~ad2]
    if len(sub):
        gap = 100 * (sub.pixel_auroc - sub.pixel_ap)
        print('\npixel AUROC minus pixel AP, over %d detector x class cells: '
              'median %.1f, max %.1f points.' % (len(sub), gap.median(), gap.max()))
        print('This is the observation the paper uses in Section 4: under severe '
              'pixel imbalance a high pixel-AUROC coexists with a much lower AP. '
              'It is supporting evidence that ranking metrics are insufficient, '
              'not a proof, and it is a property of the detector rather than of '
              'the calibration.')

    print('\nwrote pixel_benchmark.csv, pixel_benchmark_perclass.csv')


if __name__ == '__main__':
    main()
