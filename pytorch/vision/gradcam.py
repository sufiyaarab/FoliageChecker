"""Grad-CAM: which part of the leaf made the model pick its class?

Grad-CAM (Selvaraju et al., ICCV 2017) takes the last convolutional feature maps,
weights each channel by the average gradient of the class score with respect to it,
sums the channels, keeps the positive part and upsamples it to the image size.
Bright = regions that pushed the score for that class up.

Used by predict.py (--gradcam) and analyze_errors.py. Written for this project from
the paper's equations; no external Grad-CAM package is used.
"""
import numpy as np
import torch
import torch.nn.functional as F


def target_layer(model):
    """Last conv block: features[-1] for MobileNetV3 / EfficientNet, last ReLU for the scratch CNN."""
    if hasattr(model, 'features') and isinstance(model.features, torch.nn.Sequential):
        layers = list(model.features)
        if layers and isinstance(layers[-1], torch.nn.AdaptiveAvgPool2d):  # ScratchNet
            return layers[-3]  # ReLU after the last conv, before MaxPool/AvgPool
        return layers[-1]
    raise ValueError('Do not know which layer to use for Grad-CAM in this model.')


class GradCAM:
    def __init__(self, model, layer=None):
        self.model = model.eval()
        self.layer = layer if layer is not None else target_layer(model)
        self.activations = None
        self.gradients = None
        self.handle = self.layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.gradients = grad

    def remove(self):
        self.handle.remove()

    def __call__(self, images, class_idx=None):
        """images: [B, 3, H, W] (already normalised). Returns (cams [B, H, W] in 0..1, logits)."""
        with torch.enable_grad():
            images = images.clone().requires_grad_(True)
            logits = self.model(images)
            if class_idx is None:
                class_idx = logits.argmax(1)
            elif isinstance(class_idx, int):
                class_idx = torch.full((logits.shape[0],), class_idx, device=logits.device)
            self.model.zero_grad(set_to_none=True)
            logits.gather(1, class_idx.view(-1, 1)).sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)            # [B, C, 1, 1]
        cam = F.relu((weights * self.activations).sum(1, keepdim=True))    # [B, 1, h, w]
        cam = F.interpolate(cam, size=images.shape[-2:], mode='bilinear', align_corners=False)
        cam = cam[:, 0]
        flat = cam.flatten(1)
        lo, hi = flat.min(1).values.view(-1, 1, 1), flat.max(1).values.view(-1, 1, 1)
        cam = (cam - lo) / (hi - lo).clamp(min=1e-8)
        return cam.detach().cpu().numpy(), logits.detach()


def overlay(image, cam, alpha=0.45):
    """image: PIL RGB resized to the CAM size; cam: [H, W] in 0..1. Returns uint8 [H, W, 3]."""
    from matplotlib import colormaps
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
    heat = colormaps['jet'](cam)[..., :3]
    return (np.clip((1 - alpha) * rgb + alpha * heat, 0, 1) * 255).astype(np.uint8)
