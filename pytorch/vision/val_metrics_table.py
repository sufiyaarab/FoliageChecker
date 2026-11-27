"""Print accuracy and macro precision/recall/F1 from a run's saved metrics JSON.

Usage (from pytorch/vision):
    python val_metrics_table.py --model_dir experiments/plantvillage_mobilenetv3
    python val_metrics_table.py --model_dir experiments/joint_mobilenetv3 --file metrics_val_best.json
Reads metrics_val_best.json (validation metrics at the best epoch) by default.
Accuracy and macro-F1 are saved in the file; macro precision/recall are computed
here from the saved confusion matrix (rows = true class, columns = predicted class).

Like evaluate.py, the macro average is taken only over classes that appear in the split
(true count > 0). FieldPlant has 4 of the 10 classes, so its splits would otherwise divide by zero.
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
support = cm.sum(axis=1)       # true images per class
predicted = cm.sum(axis=0)     # predictions per class
present = support > 0          # classes that exist in this split

precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
denom = precision + recall
f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

print(f'File:          {path}')
print(f'Split / epoch: {m.get("split")} / {m.get("epoch")}   (images: {m.get("count")})')
print(f'Classes present: {int(present.sum())} of {len(support)}')
print(f'Accuracy:      {tp.sum() / cm.sum():.4f}   (saved in file: {m["accuracy"]:.4f})')
print(f'Macro-P:       {precision[present].mean():.4f}')
print(f'Macro-R:       {recall[present].mean():.4f}')
print(f'Macro-F1:      {f1[present].mean():.4f}   (saved in file: {m["macro_f1"]:.4f})')