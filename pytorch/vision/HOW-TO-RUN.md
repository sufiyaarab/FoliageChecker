# FoliageChecker demo UI

## Install
Unzip so `app.py` and the `demo_ui/` folder sit directly in `pytorch/vision/`
(next to `predict.py`). No new packages: it uses the Python standard library plus
the same torch/torchvision/matplotlib/Pillow the project already needs.

## Run
```
cd pytorch/vision
python app.py
```
Open http://localhost:8000. Drop 1-3 photos of one tomato plant, press **Check leaf**.

Options:
- `--ood_dataset plantvillage` uses the PlantVillage threshold (good for lab-style photos, e.g. showing an apple leaf being rejected)
- `--no_ood` turns the "not a tomato leaf" check off
- `--model_dir experiments/plantvillage_mobilenetv3` to show the baseline instead
- `--port 8080` if 8000 is busy

Needs `experiments/joint_mobilenetv3/best.pth.tar` and `ood_metrics_fieldplant.json`
(both already in the repo). Runs fully offline; fonts fall back to system fonts.

## How it works (for the defense)
- `app.py` is a tiny HTTP server. `GET /` serves `demo_ui/index.html`.
- The page reads the photos in the browser, sends them as base64 JSON to `POST /predict`.
- `app.py` calls `predict.predict_images()` (same model, energy OOD threshold and
  multi-photo averaging as the command line), then runs `gradcam.GradCAM` for the top
  class on the first accepted photo, and returns JSON with the top-3 classes, which
  photos were rejected, and the photo + heatmap as PNG data URLs.
- Rejected photos get an orange border; if all are rejected the page shows
  "This doesn't look like a tomato leaf".

## Commit
```
git checkout -b demo-ui
git add pytorch/vision/app.py pytorch/vision/demo_ui
git commit -m "Add local demo UI (app.py + demo_ui) on top of predict.py"
git push -u origin demo-ui
```
