"""Single-image inference and Grad-CAM for the project's saved SmallCNNs."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms as T
from sklearn.metrics import f1_score

from common import to_square_gray
from train import SmallCNN
from test import fit_temperature, triage_threshold, TARGET_SENS


class DemoModel:
    def __init__(self, checkpoint, val_preds=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint = Path(checkpoint)
        ck = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        self.classes = ck['classes']
        self.size = ck['args']['input_size']
        self.transform = T.Compose([T.ToTensor(), T.Normalize(*ck['norm'])])
        self.model = SmallCNN(len(self.classes), ck['args']['width'], ck['args']['dropout'])
        self.model.load_state_dict(ck['model_state'])
        self.model.to(self.device).eval()

        # Fit only on the saved validation logits from this checkpoint's best epoch.
        csv_path = Path(val_preds) if val_preds else self.checkpoint.with_name(
            self.checkpoint.stem + '_val_preds.csv')
        df = pd.read_csv(csv_path)
        y = df['true'].map(self.classes.index).to_numpy(dtype=np.int64)
        logits = df[[f'logit_{c}' for c in self.classes]].to_numpy(dtype=np.float32)
        pred = logits.argmax(axis=1)
        if not np.isfinite(logits).all() or not len(y):
            raise ValueError('Invalid validation logits.')
        if not np.isclose(f1_score(y, pred, average='macro'), ck['val_macro_f1'], atol=1e-6, rtol=0):
            raise ValueError('Validation logits do not match the checkpoint macro-F1. Regenerate them.')
        self.temperature = fit_temperature(logits, y)
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('Invalid calibration temperature.')
        self.no_tumor = self.classes.index('no_tumor')
        p_tumor = 1 - torch.softmax(torch.tensor(logits) / self.temperature, dim=1).numpy()[:, self.no_tumor]
        self.threshold = triage_threshold(p_tumor[y != self.no_tumor], TARGET_SENS)

    def predict(self, image):
        processed = to_square_gray(image, self.size)
        x = self.transform(processed).unsqueeze(0).to(self.device)
        # Capture the last convolutional block's post-ReLU activations before pooling.
        features = []
        handle = self.model.features[-1][2].register_forward_hook(
            lambda module, inputs, output: features.append(output))
        try:
            with torch.enable_grad():
                logits = self.model(x)
                probs = torch.softmax(logits / self.temperature, dim=1)[0].detach().cpu().numpy()
                idx = int(probs.argmax())
                activation = features[0]
                grads = torch.autograd.grad(logits[0, idx], activation)[0]
                weights = grads.mean(dim=(2, 3), keepdim=True)
                cam = (weights * activation).sum(dim=1).relu()[0].detach().cpu().numpy()
        finally:
            handle.remove()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(
            processed.size, Image.BILINEAR), dtype=np.float32) / 255
        original = np.asarray(processed.convert('RGB'), dtype=np.float32) / 255
        heat = matplotlib.colormaps['jet'](cam)[..., :3]
        alpha = 0.45 * cam[..., None]
        overlay = Image.fromarray(np.uint8(np.clip(original * (1-alpha) + heat * alpha, 0, 1) * 255))
        tumor = float(1 - probs[self.no_tumor])
        return ({c: float(p) for c, p in zip(self.classes, probs)}, tumor,
                tumor >= self.threshold, processed, overlay)
