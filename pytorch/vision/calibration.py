"""Calibration: when the model says "90% sure", is it right 90% of the time?

For each model and dataset this:
  1. Collects logits on the val and test tomato images.
  2. Computes ECE (expected calibration error): split predictions into 15 confidence
     bins, and in each bin compare mean confidence with accuracy. ECE is the
     bin-size-weighted average gap. 0 = perfectly calibrated.
  3. Fits temperature scaling on VAL only (Guo et al., ICML 2017): one number T,
     probabilities = softmax(logits / T), T chosen to minimise val NLL. T > 1 softens
     over-confident predictions. It never changes the predicted class, so accuracy
     stays the same.
  4. Reports ECE and NLL on TEST before and after scaling, and saves a reliability
     diagram (accuracy vs confidence per bin; the diagonal is perfect calibration).

Writes <model_dir>/calibration_<dataset>.json and reliability_<dataset>.png.
Read-only on data and checkpoints.

Run from pytorch/vision/:
    python calibration.py
    python calibration.py --model_dirs experiments/joint_mobilenetv3 --datasets fieldplant
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import utils
from model.data_loader import SIGNSDataset, make_transform
from predict import load_model

DEFAULT_MODELS = ['experiments/plantvillage_mobilenetv3',
                  'experiments/fieldplant_finetune_mobilenetv3',
                  'experiments/joint_mobilenetv3']
DATASETS = {'plantvillage': Path('data/tomato_plantvillage'),
            'fieldplant': Path('data/tomato_fieldplant')}


@torch.no_grad()
def get_logits(model, params, split_dir, device, batch_size):
    dataset = SIGNSDataset(split_dir, make_transform(params, training=False), params.num_classes)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=params.num_workers)
    logits, labels = [], []
    for images, y in loader:
        logits.append(model(images.to(device)).float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def reliability_bins(probs, labels, n_bins=15):
    """Per bin: (mean confidence, accuracy, count). Bins split confidence 0..1 evenly."""
    conf, pred = probs.max(1)
    correct = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        n = int(mask.sum())
        bins.append((float(conf[mask].mean()) if n else None,
                     float(correct[mask].mean()) if n else None, n))
    return bins


def ece(probs, labels, n_bins=15):
    total = len(labels)
    return float(sum(n / total * abs(c - a)
                     for c, a, n in reliability_bins(probs, labels, n_bins) if n))


def fit_temperature(logits, labels):
    """Find T > 0 minimising NLL of softmax(logits / T). Optimise log T so T stays positive."""
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().exp())


def plot_reliability(before, after, temperature, title, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    for ax, (name, bins) in zip(axes, [('before', before), (f'after (T={temperature:.2f})', after)]):
        width = 1 / len(bins)
        centers = np.arange(len(bins)) * width + width / 2
        acc = [a if a is not None else 0 for _, a, _ in bins]
        ax.bar(centers, acc, width=width * 0.9, color='#4c9a5a', label='accuracy')
        ax.plot([0, 1], [0, 1], '--', color='gray', label='perfect calibration')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel('confidence'); ax.set_title(name)
    axes[0].set_ylabel('accuracy')
    axes[0].legend(loc='upper left', fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate(model_dir, dataset, device, batch_size, n_bins):
    model, params = load_model(model_dir, 'best', device)
    data_dir = DATASETS[dataset]
    val_logits, val_labels = get_logits(model, params, data_dir / 'val_signs', device, batch_size)
    test_logits, test_labels = get_logits(model, params, data_dir / 'test_signs', device, batch_size)
    temperature = fit_temperature(val_logits, val_labels)

    before = test_logits.softmax(1)
    after = (test_logits / temperature).softmax(1)
    result = {
        'model_dir': model_dir, 'dataset': dataset, 'n_bins': n_bins,
        'val_count': len(val_labels), 'test_count': len(test_labels),
        'temperature_fit_on_val': temperature,
        'test_accuracy': float((before.argmax(1) == test_labels).float().mean()),
        'test_ece_before': ece(before, test_labels, n_bins),
        'test_ece_after': ece(after, test_labels, n_bins),
        'test_nll_before': float(F.cross_entropy(test_logits, test_labels)),
        'test_nll_after': float(F.cross_entropy(test_logits / temperature, test_labels)),
        'test_mean_confidence_before': float(before.max(1).values.mean()),
        'test_mean_confidence_after': float(after.max(1).values.mean()),
    }
    utils.save_dict_to_json(result, Path(model_dir) / f'calibration_{dataset}.json')
    plot_reliability(reliability_bins(before, test_labels, n_bins),
                     reliability_bins(after, test_labels, n_bins), temperature,
                     f'{Path(model_dir).name} on {dataset} test',
                     Path(model_dir) / f'reliability_{dataset}.png')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model_dirs', nargs='+', default=DEFAULT_MODELS)
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument('--n_bins', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    device = str(utils.get_device(args.device))

    rows = []
    for model_dir in args.model_dirs:
        if not (Path(model_dir) / 'best.pth.tar').exists():
            print(f'Skipping {model_dir}: no best.pth.tar')
            continue
        for dataset in args.datasets:
            print(f'Calibrating {model_dir} on {dataset} ...', flush=True)
            rows.append(evaluate(model_dir, dataset, device, args.batch_size, args.n_bins))

    print(f'\n{"model":32s} {"data":12s} {"acc":>6s} {"T":>5s} {"ECE":>6s} {"ECE(T)":>7s}'
          f' {"NLL":>6s} {"NLL(T)":>7s}')
    for r in rows:
        print(f'{Path(r["model_dir"]).name:32s} {r["dataset"]:12s} {r["test_accuracy"]:6.3f}'
              f' {r["temperature_fit_on_val"]:5.2f} {r["test_ece_before"]:6.3f}'
              f' {r["test_ece_after"]:7.3f} {r["test_nll_before"]:6.3f} {r["test_nll_after"]:7.3f}')


if __name__ == '__main__':
    main()
