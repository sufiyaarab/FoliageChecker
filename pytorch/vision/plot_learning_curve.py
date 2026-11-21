"""Plot training/validation curves from a run's history.csv.

Usage (from pytorch/vision):
    python plot_learning_curve.py --model_dir experiments/plantvillage_mobilenetv3
Saves learning_curve.png inside the model_dir.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--model_dir', default='experiments/plantvillage_mobilenetv3')
args = parser.parse_args()

df = pd.read_csv(os.path.join(args.model_dir, 'history.csv'))
best = df.loc[df['val_macro_f1'].idxmax()]  # best epoch = highest val macro-F1
best_epoch = int(best['epoch'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))

ax1.plot(df['epoch'], df['train_loss'], marker='o', label='Train loss')
ax1.plot(df['epoch'], df['val_loss'], marker='o', label='Val loss')
ax1.axvline(best_epoch, color='gray', linestyle='--', linewidth=1, label=f'Best epoch ({best_epoch})')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Cross-entropy loss')
ax1.set_title('Loss')
ax1.legend()

ax2.plot(df['epoch'], df['val_macro_f1'], marker='o', color='tab:green', label='Val macro-F1')
ax2.plot(df['epoch'], df['val_accuracy'], marker='s', color='tab:purple', label='Val accuracy')
ax2.axvline(best_epoch, color='gray', linestyle='--', linewidth=1)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Score')
ax2.set_title('Validation metrics')
ax2.legend()

for ax in (ax1, ax2):
    ax.set_xticks(df['epoch'])
    ax.grid(alpha=0.3)

fig.suptitle('MobileNetV3 on PlantVillage tomato (lab images)')
fig.tight_layout()
out = os.path.join(args.model_dir, 'learning_curve.png')
fig.savefig(out, dpi=200)
print(f'Saved {out}')
