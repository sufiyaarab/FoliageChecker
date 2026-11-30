# FoliageChecker: tomato leaf disease classification, lab to field

ARTE 4110U Final Project, Fall 2026. Group 1 (FoliageCheck): Sufiya Arab, Chimamaka Okechukwu, Julian Olano Medina.

FoliageChecker classifies a photo of a tomato leaf into 10 classes (9 diseases + healthy) and
refuses to answer for photos that don't look like a tomato leaf. It is trained on lab photos
(PlantVillage) and tested on real field photos (FieldPlant). The project asks how much a
model trained in the lab loses in the field, and whether fine-tuning or joint training fixes it.

- **Model:** MobileNetV3-Large, ImageNet-pretrained, new 10-class head (`model/net.py`).
- **Variants (the controlled experiment):** A = PlantVillage only (baseline),
  B = A fine-tuned on FieldPlant, C = joint training on PlantVillage + FieldPlant.
- **Extras:** OOD rejection (energy score), calibration (ECE + temperature scaling),
  Grad-CAM and error analysis, multi-photo prediction, a local demo UI.

All code lives in `pytorch/vision/`, built on the course starter repository (see References).
Run every command below from `pytorch/vision/`.

## Results (test sets, best checkpoint chosen by validation macro-F1)

| Model | PlantVillage test acc / macro-F1 (n=2,723) | FieldPlant test acc / macro-F1 (n=133) |
|---|---|---|
| A. PlantVillage baseline | 0.990 / 0.989 | 0.105 / 0.075 |
| B. FieldPlant fine-tune | 0.661 / 0.542 | 0.842 / 0.833 |
| C. Joint (final model) | **0.998 / 0.998** | **0.895 / 0.866** |

OOD rejection (energy score, AUROC, tomato vs other crops) and calibration (test ECE, before → after temperature scaling):

| Model | OOD AUROC PlantVillage | OOD AUROC FieldPlant | ECE PlantVillage | ECE FieldPlant |
|---|---|---|---|---|
| A | 0.934 | 0.690 | 0.004 → 0.004 | 0.742 → 0.135 |
| B | 0.631 | 0.680 | 0.151 → 0.027 | 0.092 → 0.091 |
| C | 0.977 | 0.756 | 0.002 → 0.002 | 0.084 → 0.064 |

Every number comes from a JSON file in `experiments/<model>/`: `metrics_*.json`,
`ood_metrics_*.json`, `calibration_*.json`. Each experiment folder also holds `params.json`,
`params_resolved.json`, `train.log`, `history.csv` and `environment.json` (package versions,
device, git commit). All runs use seed 4110.

## 1. Setup

Python 3.10 or newer. Install a torch/torchvision pair for your hardware from
https://pytorch.org/get-started/locally/, then:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r pytorch/vision/requirements.txt
cd pytorch/vision
```

Everything runs on CPU (slow for training, fine for evaluation and the demo). A CUDA GPU
(e.g. a Colab T4) is recommended for retraining.

## 2. Trained weights (needed for the demo and evaluation, no retraining)

The checkpoints are too large for Git, so they are attached to the GitHub Release
[`weights-v1`](https://github.com/ARTE4110U-Fall2026/project-group-01/releases/tag/weights-v1).
Download each file and save it as `best.pth.tar` in its experiment folder:

| Release file | Save as |
|---|---|
| `plantvillage_mobilenetv3_best.pth.tar` | `experiments/plantvillage_mobilenetv3/best.pth.tar` |
| `fieldplant_finetune_mobilenetv3_best.pth.tar` | `experiments/fieldplant_finetune_mobilenetv3/best.pth.tar` |
| `joint_mobilenetv3_best.pth.tar` | `experiments/joint_mobilenetv3/best.pth.tar` |

The demo only needs the joint model.

## 3. Demo

```bash
python app.py                     # local web page at http://localhost:8000
python predict.py --image leaf.jpg
python predict.py --image a.jpg b.jpg c.jpg            # several photos of one plant
python predict.py --image leaf.jpg --gradcam out.png   # also save a Grad-CAM heatmap
```

Both use the joint model. A photo whose energy score is below the threshold from
`ood_metrics_fieldplant.json` is rejected as "not a tomato leaf". With several photos,
the probabilities of the accepted photos are averaged. To show rejection on a lab-style
photo of another crop, add `--ood_dataset plantvillage`. `app.py` uses only the Python
standard library on top of `predict.py` and `gradcam.py`, and works offline.

## 4. Data

Raw data goes to `data/raw/` and is never committed.

```bash
python download_data.py --dataset plantvillage        # needs git
export ROBOFLOW_API_KEY=...                           # PowerShell: $env:ROBOFLOW_API_KEY="..."
python download_data.py --dataset fieldplant          # needs a free Roboflow key

python build_tomato_dataset.py --source plantvillage --seed 4110   # -> data/tomato_plantvillage
python build_tomato_dataset.py --source fieldplant --seed 4110     # -> data/tomato_fieldplant
python build_joint_dataset.py                                      # -> data/tomato_joint
```

- **PlantVillage** [1]: tomato classes only, exact duplicates removed, stratified 70/15/15 split.
- **FieldPlant** [2] (CC BY 4.0): each tomato leaf box is cropped to its own image; the split is
  grouped by source photo so leaves from one photo never land in two splits. Its classes are
  mapped onto the PlantVillage labels with `tomato_label_map.json`; Brown spots and bacterial
  wilt have no PlantVillage match and are dropped. 817 leaves: train 569 / val 115 / test 133.
- **OOD:** other PlantVillage crops and FieldPlant cassava/corn go to `data/*/ood/` for
  rejection tests only.
- `data/*/split_manifest.json` (committed) lists every file per split with the seed and a
  SHA-256, so the same seed and raw data give the same split.

## 5. Retrain and evaluate

```bash
# A. PlantVillage baseline
python train.py --data_dir data/tomato_plantvillage --model_dir experiments/plantvillage_mobilenetv3
python evaluate.py --data_dir data/tomato_plantvillage --model_dir experiments/plantvillage_mobilenetv3 --split test
python evaluate.py --data_dir data/tomato_fieldplant --model_dir experiments/plantvillage_mobilenetv3 --split test --tag fieldplant

# B. FieldPlant fine-tune, starting from A
python train.py --data_dir data/tomato_fieldplant --model_dir experiments/fieldplant_finetune_mobilenetv3 \
    --init_from experiments/plantvillage_mobilenetv3/best.pth.tar
python evaluate.py --data_dir data/tomato_fieldplant --model_dir experiments/fieldplant_finetune_mobilenetv3 --split test
python evaluate.py --data_dir data/tomato_plantvillage --model_dir experiments/fieldplant_finetune_mobilenetv3 --split test --tag plantvillage

# C. Joint training, starting from A
python train.py --data_dir data/tomato_joint --model_dir experiments/joint_mobilenetv3 \
    --init_from experiments/plantvillage_mobilenetv3/best.pth.tar
python evaluate.py --data_dir data/tomato_plantvillage --model_dir experiments/joint_mobilenetv3 --split test --tag plantvillage
python evaluate.py --data_dir data/tomato_fieldplant --model_dir experiments/joint_mobilenetv3 --split test --tag fieldplant
```

Hyperparameters are in each `experiments/<model>/params.json` (AdamW, weight decay 1e-4,
224×224, horizontal/vertical flips, dropout 0.2; lr 3e-4 for A and 1e-4 for B and C).
`train.py` keeps the epoch with the best validation macro-F1. Use `--overwrite` to restart
a run in an existing folder.

## 6. Analysis scripts (read-only; need the weights and the data)

```bash
python ood_eval.py          # MSP vs energy OOD scores, AUROC, FPR@95TPR, val-set threshold
python calibration.py       # ECE, temperature scaling fit on val, reliability diagrams
python analyze_errors.py    # predictions.csv, top confusions, Grad-CAM grids of mistakes
python plot_results.py      # report figures -> plots/
```

## Repository layout

```
pytorch/vision/
  download_data.py, build_tomato_dataset.py, build_joint_dataset.py   data
  model/net.py, model/data_loader.py                                    model and loader
  train.py, evaluate.py, utils.py                                       training and metrics
  ood_eval.py, calibration.py, analyze_errors.py, gradcam.py            analysis
  predict.py, app.py, demo_ui/                                          demo
  plot_results.py, plot_learning_curve.py, val_metrics_table.py         figures and tables
  experiments/<model>/                                                  configs, logs, metrics
  plots/                                                                report figures
```

Who did what: see [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## Reproducibility checklist

- [x] Data split is rebuilt by a script with a fixed seed (4110) and a committed manifest
- [x] Every experiment folder has its config, log, history and environment
- [x] Seeds set and recorded in `params.json`
- [x] Model selection on validation; test reported for the selected checkpoints
- [x] Weights available without retraining (GitHub Release)
- [x] Demo runs from the tagged commit (`final`)
- [x] No data, credentials or large weights in Git

## References

[1] D. P. Hughes and M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," arXiv:1511.08060, 2015. Data: https://github.com/spMohanty/PlantVillage-Dataset

[2] FieldPlant dataset, Roboflow Universe, https://universe.roboflow.com/plant-disease-detection/fieldplant (CC BY 4.0).

[3] A. Howard et al., "Searching for MobileNetV3," in Proc. ICCV, 2019. Implementation: torchvision `mobilenet_v3_large`.

[4] W. Liu, X. Wang, J. Owens and Y. Li, "Energy-based out-of-distribution detection," in Proc. NeurIPS, 2020.

[5] D. Hendrycks and K. Gimpel, "A baseline for detecting misclassified and out-of-distribution examples in neural networks," in Proc. ICLR, 2017.

[6] C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. ICML, 2017.

[7] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in Proc. ICCV, 2017.

**Code adapted:** the project structure (`train.py`, `evaluate.py`, `utils.py`, `model/`,
`search_hyperparams.py`, `synthesize_results.py`) comes from the ARTE 4110U course starter
repository, itself based on the Stanford CS230 PyTorch examples (MIT License, see `LICENSE`).
`gradcam.py`, `ood_eval.py` and `calibration.py` were written for this project from the papers
above, with no external Grad-CAM or calibration package. Parts of the code were drafted with
Claude (Anthropic); see the AI disclosure in CONTRIBUTIONS.md.
