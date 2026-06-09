"""Fit a single image with a SIREN and a ReLU-MLP neural field, and compare.

    python -m scripts.fit_image --model SIREN --steps 1000
"""

import argparse

import torch

from neural_fields.data import CoordinateImage, set_seed
from neural_fields.train import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["SIREN", "MLP"], default="SIREN")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--save-dir", default=None)
    args = parser.parse_args()

    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CoordinateImage(height=args.height)

    model_kwargs = dict(in_features=2, out_features=1, hidden_features=256, hidden_layers=3)
    if args.model == "MLP":
        model_kwargs["activation"] = "ReLU"

    train(
        model=args.model,
        dataset=dataset,
        lr=args.lr,
        total_steps=args.steps,
        steps_til_summary=max(1, args.steps // 5),
        device=device,
        plot=not args.no_plot,
        save_dir=args.save_dir,
        **model_kwargs,
    )


if __name__ == "__main__":
    main()
