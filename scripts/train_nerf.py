"""Train a NeRF on a Blender-synthetic scene (e.g. the lego scene).

Download a scene from the NeRF-synthetic dataset and point --data at the scene
directory (the one containing transforms_train.json):

    python -m scripts.train_nerf --data data/nerf_synthetic/lego --iters 20000

Outputs (periodic renders + a final 360-degree orbit / spin.gif) go to --out.
"""

import argparse

from nerf.train import train_nerf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="scene dir with transforms_*.json")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--downsample", type=int, default=2)
    parser.add_argument("--iters", type=int, default=20000)
    parser.add_argument("--rays", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--near", type=float, default=2.0)
    parser.add_argument("--far", type=float, default=6.0)
    args = parser.parse_args()

    train_nerf(
        data_root=args.data,
        out_dir=args.out,
        downsample=args.downsample,
        iters=args.iters,
        rays_per_batch=args.rays,
        n_samples=args.samples,
        lr=args.lr,
        near=args.near,
        far=args.far,
    )


if __name__ == "__main__":
    main()
