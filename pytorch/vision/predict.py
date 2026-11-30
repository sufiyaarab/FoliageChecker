"""FoliageChecker demo: diagnose a tomato leaf from one or more photos.

    python predict.py --image leaf.jpg
    python predict.py --image a.jpg b.jpg c.jpg          # several photos of the same plant
    python predict.py --image leaf.jpg --gradcam out.png  # also save a Grad-CAM heatmap
    python predict.py --image leaf.jpg --json             # machine-readable output

Steps for each photo:
  1. Resize to 224x224 and normalise exactly as in training (make_transform).
  2. Run the model, get logits for the 10 tomato classes.
  3. OOD check: energy score = logsumexp(logits). If it is below the threshold that
     ood_eval.py fixed on the validation tomato images (keeps 95% of real tomato
     leaves), the photo is rejected as "not a tomato leaf this model knows".
Multi-photo: the softmax probabilities of the photos that passed the OOD check are
averaged, and the diagnosis is the top class of that average. If every photo is
rejected, the plant is rejected.

The threshold is read from <model_dir>/ood_metrics_<ood_dataset>.json (run ood_eval.py
first). Pass --threshold to set it by hand, or --no_ood to switch the check off.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

import utils
from model.data_loader import make_transform
from model.net import Net

# Index order = sorted PlantVillage folder names, same as data/*/classes.json.
CLASS_NAMES = ['Bacterial spot', 'Early blight', 'Late blight', 'Leaf mold',
               'Septoria leaf spot', 'Spider mites', 'Target spot',
               'Yellow leaf curl virus', 'Mosaic virus', 'Healthy']


def load_model(model_dir, restore_file='best', device='cpu'):
    state = torch.load(Path(model_dir) / f'{restore_file}.pth.tar', map_location='cpu',
                       weights_only=True)
    params = utils.Params(Path(model_dir) / 'params.json')
    params.__dict__.update(state['params'])
    params.pretrained = False  # weights come from the checkpoint; no ImageNet download
    model = Net(params)
    model.load_state_dict(state['state_dict'])
    return model.to(device).eval(), params


def load_threshold(model_dir, ood_dataset, score='energy'):
    path = Path(model_dir) / f'ood_metrics_{ood_dataset}.json'
    if not path.exists():
        return None
    return float(json.loads(path.read_text(encoding='utf-8'))[score]['threshold_from_val'])


def load_temperature(model_dir, dataset):
    """Temperature fit on val by calibration.py; 1.0 (no scaling) if the file is missing."""
    path = Path(model_dir) / f'calibration_{dataset}.json'
    if not path.exists():
        return 1.0
    return float(json.loads(path.read_text(encoding='utf-8'))['temperature_fit_on_val'])


def ood_score(logits, score='energy'):
    if score == 'energy':
        return torch.logsumexp(logits, dim=-1)
    return logits.softmax(dim=-1).max(dim=-1).values  # msp


def predict_images(model, params, images, threshold=None, score='energy', top_k=3,
                   device='cpu', temperature=1.0):
    """images: list of PIL images of one plant. Returns a dict (used by the CLI and a frontend)."""
    transform = make_transform(params, training=False)
    batch = torch.stack([transform(im.convert('RGB')) for im in images]).to(device)
    with torch.no_grad():
        logits = model(batch).float().cpu()
    # Temperature only rescales the shown confidences (calibration). The OOD score stays on
    # the raw logits because its threshold was fit on raw logits; the top class is unchanged.
    probs = (logits / temperature).softmax(dim=-1)
    scores = ood_score(logits, score)
    accepted = [threshold is None or float(s) >= threshold for s in scores]

    per_photo = []
    for i in range(len(images)):
        top = probs[i].topk(top_k)
        per_photo.append({
            'accepted': accepted[i], 'ood_score': float(scores[i]),
            'top': [{'class_id': int(c), 'name': CLASS_NAMES[int(c)], 'probability': float(p)}
                    for p, c in zip(top.values, top.indices)]})

    result = {'num_photos': len(images), 'num_accepted': sum(accepted), 'temperature': temperature,
              'ood_score_type': score, 'threshold': threshold, 'photos': per_photo}
    if not any(accepted):
        result.update(rejected=True, message="This doesn't look like a tomato leaf the model knows.")
        return result
    mean = probs[torch.tensor(accepted)].mean(dim=0)
    top = mean.topk(top_k)
    result.update(rejected=False,
                  prediction={'class_id': int(top.indices[0]), 'name': CLASS_NAMES[int(top.indices[0])],
                              'probability': float(top.values[0])},
                  top=[{'class_id': int(c), 'name': CLASS_NAMES[int(c)], 'probability': float(p)}
                       for p, c in zip(top.values, top.indices)])
    return result


def save_gradcam(model, params, image, class_id, out_path, device='cpu'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from gradcam import GradCAM, overlay
    tensor = make_transform(params, training=False)(image.convert('RGB')).unsqueeze(0).to(device)
    cam_tool = GradCAM(model)
    cam, _ = cam_tool(tensor, class_idx=class_id)
    cam_tool.remove()
    shown = image.convert('RGB').resize((params.image_size, params.image_size))
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
    axes[0].imshow(shown); axes[0].set_title('photo')
    axes[1].imshow(overlay(shown, cam[0])); axes[1].set_title(f'Grad-CAM: {CLASS_NAMES[class_id]}')
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image', nargs='+', required=True, help='one or more photos of one plant')
    parser.add_argument('--model_dir', default='experiments/joint_mobilenetv3')
    parser.add_argument('--restore_file', default='best', choices=['best', 'last'])
    parser.add_argument('--ood_score', default='energy', choices=['energy', 'msp'])
    parser.add_argument('--ood_dataset', default='fieldplant', choices=['fieldplant', 'plantvillage'],
                        help='which ood_metrics_<dataset>.json threshold to use')
    parser.add_argument('--threshold', type=float, default=None, help='override the OOD threshold')
    parser.add_argument('--no_ood', action='store_true', help='skip the OOD check')
    parser.add_argument('--top_k', type=int, default=3)
    parser.add_argument('--no_calibration', action='store_true',
                        help='show raw softmax confidences instead of temperature-scaled ones')
    parser.add_argument('--gradcam', default=None, help='save a Grad-CAM figure of the first accepted photo')
    parser.add_argument('--json', action='store_true', help='print JSON only')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    device = str(utils.get_device(args.device))
    model, params = load_model(args.model_dir, args.restore_file, device)
    threshold = None
    if not args.no_ood:
        threshold = args.threshold if args.threshold is not None else \
            load_threshold(args.model_dir, args.ood_dataset, args.ood_score)
        if threshold is None and not args.json:
            print(f'No ood_metrics_{args.ood_dataset}.json in {args.model_dir}: run ood_eval.py '
                  'first or pass --threshold. OOD check is off.')

    images = []
    for path in args.image:
        with Image.open(path) as im:
            images.append(im.convert('RGB'))
    temperature = 1.0 if args.no_calibration else load_temperature(args.model_dir, args.ood_dataset)
    result = predict_images(model, params, images, threshold, args.ood_score, args.top_k, device,
                            temperature)
    result['images'] = args.image

    if args.gradcam and not result['rejected']:
        first = next(i for i, p in enumerate(result['photos']) if p['accepted'])
        save_gradcam(model, params, images[first], result['prediction']['class_id'],
                     args.gradcam, device)
        result['gradcam'] = args.gradcam

    if args.json:
        print(json.dumps(result, indent=2))
        return
    thr = 'off' if threshold is None else f'{threshold:.2f}'
    for path, photo in zip(args.image, result['photos']):
        status = 'ok' if photo['accepted'] else 'REJECTED (not a tomato leaf?)'
        print(f'{Path(path).name}: {args.ood_score} score {photo["ood_score"]:.2f} '
              f'(threshold {thr}) -> {status}; top guess {photo["top"][0]["name"]} '
              f'{photo["top"][0]["probability"]:.1%}')
    print()
    if result['rejected']:
        print('Result: ' + result['message'])
    else:
        print(f'Diagnosis from {result["num_accepted"]} of {result["num_photos"]} photo(s) '
              f'(confidence calibrated, T={temperature:.2f}):')
        for i, t in enumerate(result['top'], 1):
            print(f'  {i}. {t["name"]:24s} {t["probability"]:6.1%}')
    if result.get('gradcam'):
        print(f'Grad-CAM saved to {result["gradcam"]}')


if __name__ == '__main__':
    main()
