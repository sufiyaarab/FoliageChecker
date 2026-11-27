"""Error analysis + Grad-CAM for one or more trained models on a test split.

For every model and dataset this writes, in <model_dir>/analysis_<dataset>_<split>/:
    predictions.csv        one row per image: file, true, predicted, confidence, energy, correct
    summary.json           accuracy, most common confusions, confidence of right vs wrong,
                           and (if ood_metrics_<dataset>.json exists) how many errors the
                           OOD threshold would have caught
    errors_gradcam.png     the most confident mistakes, photo + Grad-CAM for the predicted class
    correct_gradcam.png    one correct example per class, photo + Grad-CAM
Read-only on data and checkpoints.

Run from pytorch/vision/:
    python analyze_errors.py
    python analyze_errors.py --model_dirs experiments/joint_mobilenetv3 --datasets fieldplant
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import utils
from gradcam import GradCAM, overlay
from model.data_loader import SIGNSDataset, make_transform
from predict import CLASS_NAMES, load_model, load_threshold

DEFAULT_MODELS = ['experiments/plantvillage_mobilenetv3',
                  'experiments/fieldplant_finetune_mobilenetv3',
                  'experiments/joint_mobilenetv3']
DATASETS = {'plantvillage': Path('data/tomato_plantvillage'),
            'fieldplant': Path('data/tomato_fieldplant')}


@torch.no_grad()
def predict_split(model, params, split_dir, device, batch_size):
    dataset = SIGNSDataset(split_dir, make_transform(params, training=False), params.num_classes)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=params.num_workers)
    logits = torch.cat([model(x.to(device)).float().cpu() for x, _ in loader])
    return dataset.filenames, np.array(dataset.labels), logits


def cam_grid(model, params, device, rows, out_path, title):
    """rows: list of (path, true, pred, conf). Grad-CAM is for the predicted class."""
    if not rows:
        return
    transform = make_transform(params, training=False)
    cam_tool = GradCAM(model)
    cols = 4
    n_rows = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols * 2, figsize=(cols * 2 * 1.9, n_rows * 2.2),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for i, (path, true, pred, conf) in enumerate(rows):
        with Image.open(path) as im:
            image = im.convert('RGB')
        cam, _ = cam_tool(transform(image).unsqueeze(0).to(device), class_idx=int(pred))
        shown = image.resize((params.image_size, params.image_size))
        r, c = divmod(i, cols)
        axes[r, 2 * c].imshow(shown)
        axes[r, 2 * c].set_title(f'true: {CLASS_NAMES[true]}', fontsize=7)
        axes[r, 2 * c + 1].imshow(overlay(shown, cam[0]))
        axes[r, 2 * c + 1].set_title(f'pred: {CLASS_NAMES[pred]} {conf:.0%}', fontsize=7,
                                     color='black' if true == pred else 'firebrick')
    cam_tool.remove()
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def analyze(model_dir, dataset, split, device, batch_size, n_errors):
    model, params = load_model(model_dir, 'best', device)
    data_dir = DATASETS[dataset]
    files, labels, logits = predict_split(model, params, data_dir / f'{split}_signs', device,
                                          batch_size)
    probs = logits.softmax(1)
    conf, preds = probs.max(1)
    conf, preds = conf.numpy(), preds.numpy()
    energy = torch.logsumexp(logits, 1).numpy()
    correct = preds == labels
    out_dir = Path(model_dir) / f'analysis_{dataset}_{split}'
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / 'predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['file', 'true', 'true_name', 'pred', 'pred_name', 'confidence',
                         'energy', 'correct'])
        for f, t, p, c, e, ok in zip(files, labels, preds, conf, energy, correct):
            writer.writerow([Path(f).name, t, CLASS_NAMES[t], p, CLASS_NAMES[p],
                             f'{c:.4f}', f'{e:.4f}', int(ok)])

    pairs = Counter((int(t), int(p)) for t, p, ok in zip(labels, preds, correct) if not ok)
    summary = {
        'model_dir': model_dir, 'dataset': dataset, 'split': split, 'count': int(len(labels)),
        'accuracy': float(correct.mean()), 'num_errors': int((~correct).sum()),
        'top_confusions': [{'true': CLASS_NAMES[t], 'pred': CLASS_NAMES[p], 'count': n}
                           for (t, p), n in pairs.most_common(10)],
        'errors_per_true_class': {CLASS_NAMES[c]: int(((labels == c) & ~correct).sum())
                                  for c in sorted(set(labels.tolist()))},
        'mean_confidence_correct': float(conf[correct].mean()) if correct.any() else None,
        'mean_confidence_wrong': float(conf[~correct].mean()) if (~correct).any() else None,
        'wrong_with_confidence_over_90': int(((~correct) & (conf > 0.9)).sum()),
    }
    threshold = load_threshold(model_dir, dataset, 'energy')
    if threshold is not None:
        rejected = energy < threshold
        summary['ood_energy_threshold'] = threshold
        summary['errors_rejected_by_ood'] = int((rejected & ~correct).sum())
        summary['correct_rejected_by_ood'] = int((rejected & correct).sum())
    utils.save_dict_to_json(summary, out_dir / 'summary.json')

    wrong = np.where(~correct)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:n_errors]  # most confident mistakes first
    name = Path(model_dir).name
    cam_grid(model, params, device,
             [(files[i], int(labels[i]), int(preds[i]), float(conf[i])) for i in wrong],
             out_dir / 'errors_gradcam.png',
             f'{name} on {dataset} {split}: most confident mistakes')
    examples = []
    for c in sorted(set(labels.tolist())):
        idx = np.where(correct & (labels == c))[0]
        if len(idx):
            i = idx[np.argmax(conf[idx])]
            examples.append((files[i], int(labels[i]), int(preds[i]), float(conf[i])))
    cam_grid(model, params, device, examples, out_dir / 'correct_gradcam.png',
             f'{name} on {dataset} {split}: correct examples')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model_dirs', nargs='+', default=DEFAULT_MODELS)
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument('--split', default='test', choices=['val', 'test'])
    parser.add_argument('--n_errors', type=int, default=16)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    device = str(utils.get_device(args.device))
    for model_dir in args.model_dirs:
        if not (Path(model_dir) / 'best.pth.tar').exists():
            print(f'Skipping {model_dir}: no best.pth.tar')
            continue
        for dataset in args.datasets:
            print(f'Analyzing {model_dir} on {dataset} {args.split} ...', flush=True)
            s = analyze(model_dir, dataset, args.split, device, args.batch_size, args.n_errors)
            top = ', '.join(f'{c["true"]}->{c["pred"]} x{c["count"]}' for c in s['top_confusions'][:3])
            print(f'  acc {s["accuracy"]:.3f}, {s["num_errors"]} errors; top: {top or "none"}')
            print(f'  mean confidence right {s["mean_confidence_correct"]}, '
                  f'wrong {s["mean_confidence_wrong"]}')


if __name__ == '__main__':
    main()
