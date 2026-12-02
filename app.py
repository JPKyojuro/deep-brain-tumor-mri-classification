"""Gradio demo for the brain MRI classification research prototype."""
import argparse
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
from demo_inference import DemoModel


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

    with gr.Blocks() as demo:
        gr.Markdown('# Brain Tumor MRI Classification\n'
                    'CS 4391 — Educational research prototype. Not for medical diagnosis. '
                    'Use only public dataset examples, not personal patient scans.')
        gr.Markdown(f'Checkpoint: `{model.checkpoint.name}` · '
                    f'Validation-fitted temperature: {model.temperature:.3f}')
        with gr.Row():
            with gr.Column():
                image = gr.Image(type='pil', label='Upload MRI slice')
                button = gr.Button('Analyze MRI', variant='primary')
            with gr.Column():
                probs = gr.Label(num_top_classes=len(model.classes), label='Calibrated class probabilities')
                triage = gr.Markdown()
        with gr.Row():
            processed = gr.Image(label='Preprocessed MRI', interactive=False)
            overlay = gr.Image(label='Grad-CAM (predicted class)', interactive=False)
        gr.Markdown('Grad-CAM highlights regions influencing a prediction. It is not a tumor boundary or verified localization.')
        button.click(classify, inputs=image, outputs=[probs, triage, processed, overlay], concurrency_limit=1)
    return demo


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default='outputs/checkpoints/cnn_seed0.pt')
    parser.add_argument('--val-preds', help='Matching raw validation-logit CSV from training')
    parser.add_argument('--share', action='store_true', help='Create a public temporary Gradio link')
    args = parser.parse_args()
    model = DemoModel(args.ckpt, args.val_preds)
    build_app(model).launch(share=args.share)
