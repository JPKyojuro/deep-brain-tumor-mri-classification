"""Gradio demo for the brain MRI classification research prototype."""
import argparse
import sys
from pathlib import Path
import random
from PIL import Image

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
from demo_inference import DemoModel

from common import (
    load_config,
    load_exclusions,
    find_split_dirs,
    IMG_EXTS
)


def get_examples():
    cfg = load_config(ROOT / "config.yaml")
    excluded = load_exclusions(cfg)

    root = ROOT / cfg["data"]["root"]

    if not root.exists():
        return []

    val_dir = find_split_dirs(root)["val"]

    rng = random.Random(42)
    examples = []

    for class_dir in sorted(val_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        images = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMG_EXTS
            and p.name not in excluded
        )

        selected = rng.sample(
            images, min(2, len(images))
        )

        for i, path in enumerate(selected, 1):
            label = class_dir.name.replace("_", " ")
            examples.append(
                (f"{label.title()} - Example {i}", str(path))
            )

    return examples

def build_app(model):
    def classify(image):
        if image is None:
            raise gr.Error('Upload an MRI image first.')
        probs, tumor, flagged, processed, overlay = model.predict(image)
        triage = 'Flagged for review' if flagged else 'Not flagged by model'
        summary = (f'**Triage:** {triage}\n\n'
                   f'**Tumor probability:** {tumor:.1%}  |  '
                   f'**Threshold:** {model.threshold:.1%}')
        return probs, summary, processed, overlay
    
    def load_example(path):
        if path is None:
            return None

        with Image.open(path) as img:
            return img.convert("RGB")

    def analyze_occlusion(image, patch_size):
        if image is None:
            raise gr.Error('Upload an MRI image first.')
        return model.occlusion(image, patch_size=int(patch_size), stride=int(patch_size)//2)

    with gr.Blocks() as demo:
        gr.Markdown('# Brain Tumor MRI Classification\n'
                    'CS 4391 — Educational research prototype. Not for medical diagnosis. '
                    'Use only public dataset examples, not personal patient scans.')
        gr.Markdown(f'Checkpoint: `{model.checkpoint.name}` · '
                    f'Validation-fitted temperature: {model.temperature:.3f}')
        with gr.Row():
            with gr.Column():
                example = gr.Dropdown(
                    choices=get_examples(),
                    label="Select a validation example",
                    value=None
                )

                image = gr.Image(
                    type='pil',
                    label='Upload MRI slice'
                )

                button = gr.Button(
                    'Analyze MRI',
                    variant='primary'
                )
            with gr.Column():
                probs = gr.Label(num_top_classes=len(model.classes), label='Calibrated class probabilities')
                triage = gr.Markdown()
        with gr.Row():
            processed = gr.Image(label='Preprocessed MRI', interactive=False)
            overlay = gr.Image(label='Grad-CAM (predicted class)', interactive=False)
        gr.Markdown('Grad-CAM highlights regions influencing a prediction. It is not a tumor boundary or verified localization.')
        button.click(classify, inputs=image, outputs=[probs, triage, processed, overlay], concurrency_limit=1, concurrency_id='model_inference')
        gr.Markdown('## Occlusion sensitivity\n'
                    'Cover one patch at a time and measure the change in the original '
                    'predicted class score. Red = score decreases; blue = score increases. '
                    'Masking may introduce artifacts; neither map verifies tumor location.')
        with gr.Row():
            patch_size = gr.Radio([24, 32, 48], value=32, label='Patch size (pixels)')
            occlusion_button = gr.Button('Analyze occlusion', variant='secondary')
        with gr.Row():
            occlusion_map = gr.Image(label='Occlusion sensitivity', interactive=False)
            strongest_patch = gr.Image(label='Strongest decreasing patch', interactive=False)
        occlusion_summary = gr.Markdown()
        # Both callbacks share a queue group so Grad-CAM hooks and occlusion never overlap.
        occlusion_button.click(analyze_occlusion, inputs=[image, patch_size],
                               outputs=[occlusion_map, strongest_patch, occlusion_summary],
                               concurrency_limit=1, concurrency_id='model_inference')
        image.change(lambda: (None, None, None, None, None, None, None),
                     outputs=[probs, triage, processed, overlay, occlusion_map,
                              strongest_patch, occlusion_summary], queue=False)
        example.change(
            fn=load_example,
            inputs=example,
            outputs=image
        )
    return demo


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default='outputs/checkpoints/cnn_seed0.pt')
    parser.add_argument('--val-preds', help='Matching raw validation-logit CSV from training')
    parser.add_argument('--share', action='store_true', help='Create a public temporary Gradio link')
    args = parser.parse_args()
    model = DemoModel(args.ckpt, args.val_preds)
    build_app(model).launch(share=args.share)
