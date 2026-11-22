"""Print accuracy and macro precision/recall/F1 from a run's saved metrics JSON.

Usage (from pytorch/vision):
    python val_metrics_table.py --model_dir experiments/plantvillage_mobilenetv3
Reads metrics_val_best.json (validation metrics at the best epoch).
Accuracy and macro-F1 are saved in the file; macro precision/recall are computed
here from the saved confusion matrix (rows = true class, columns = predicted class).
"""
import argparse
import json
import os

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--model_dir', default='experiments/plantvillage_mobilenetv3')
parser.add_argument('--file', default='metrics_val_best.json')
args = parser.parse_args()

path = os.path.join(args.model_dir, args.file)
with open(path) as f:
    m = json.load(f)

cm = np.array(m['confusion_matrix'], dtype=float)
tp = np.diag(cm)
precision = tp / cm.sum(axis=0)   # per class: correct / predicted as that class
recall = tp / cm.sum(axis=1)      # per class: correct / actually that class
f1 = 2 * precision * recall / (precision + recall)

print(f'File:          {path}')
print(f'Split / epoch: {m["split"]} / {m["epoch"]}   (images: {m["count"]})')
print(f'Accuracy:      {tp.sum() / cm.sum():.4f}   (saved in file: {m["accuracy"]:.4f})')
print(f'Macro-P:       {precision.mean():.4f}')
print(f'Macro-R:       {recall.mean():.4f}')
print(f'Macro-F1:      {f1.mean():.4f}   (saved in file: {m["macro_f1"]:.4f})')
