"""Sweep pruning ratio vs robust accuracy (PGD / AutoAttack) using diffusion purification.

This script is designed to work with the Diff-Pruning DDPM CIFAR-10 pipeline.
It measures classification accuracy on adversarial examples *after* optional
DDIM-based purification using the (pruned) diffusion UNet.

Note: By default attacks are generated against the classifier only (oblivious
attacks). This is the most common quick evaluation, but it is not a fully
adaptive threat model against the purifier.
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, ToTensor

from diffusers import DDIMScheduler
from diffusers.models import UNet2DModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # Diffusion / pruning
    parser.add_argument(
        "--base_model_path",
        type=str,
        default=os.path.join("pretrained", "ddpm_ema_cifar10"),
        help="Path to the unpruned DDPM model folder (diffusers format).",
    )
    parser.add_argument(
        "--ratios",
        type=str,
        default="0,0.1,0.2,0.3",
        help="Comma-separated pruning ratios to evaluate. Use 0 for unpruned.",
    )
    parser.add_argument(
        "--pruner",
        type=str,
        default="diff-pruning",
        choices=["taylor", "random", "magnitude", "reinit", "diff-pruning"],
    )
    parser.add_argument(
        "--prune_dataset",
        type=str,
        default="cifar10",
        help="Dataset for gradient-based pruning (used by taylor/diff-pruning).",
    )
    parser.add_argument(
        "--prune_batch_size",
        type=int,
        default=128,
        help="Batch size for pruning gradient accumulation.",
    )
    parser.add_argument(
        "--prune_thr",
        type=float,
        default=0.05,
        help="Threshold for diff-pruning (same meaning as ddpm_prune.py --thr).",
    )
    parser.add_argument(
        "--pruned_root",
        type=str,
        default=os.path.join("run", "robust_sweep"),
        help="Folder where pruned models will be stored.",
    )
    parser.add_argument(
        "--force_prune",
        action="store_true",
        help="Re-run pruning even if a pruned model folder exists.",
    )

    # Purification settings
    parser.add_argument(
        "--purify",
        action="store_true",
        help="Enable diffusion purification. If not set, measures robust accuracy without purification.",
    )
    parser.add_argument(
        "--purify_t",
        type=int,
        default=250,
        help="Starting diffusion timestep for adding noise before denoising (0..999).",
    )
    parser.add_argument(
        "--ddim_steps",
        type=int,
        default=50,
        help="Number of DDIM inference steps for purification.",
    )
    parser.add_argument(
        "--ddim_eta",
        type=float,
        default=0.0,
        help="DDIM eta (0 = deterministic).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for purification noise.",
    )

    # Classifier / evaluation
    parser.add_argument(
        "--classifier",
        type=str,
        default="Standard",
        help="robustbench model name (e.g. Standard, Carmon2019Unlabeled, Rebuffi2021Fixing_70_16_cutmix_extra).",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1000,
        help="How many CIFAR-10 test samples to evaluate (<=10000).",
    )
    parser.add_argument(
        "--results_csv",
        type=str,
        default=os.path.join("run", "robust_sweep", "results.csv"),
        help="Output CSV path.",
    )

    # Attacks
    parser.add_argument(
        "--attack",
        type=str,
        default="pgd",
        choices=["pgd", "autoattack"],
    )
    parser.add_argument("--eps", type=float, default=8 / 255)
    parser.add_argument("--pgd_steps", type=int, default=20)
    parser.add_argument("--pgd_alpha", type=float, default=2 / 255)
    parser.add_argument(
        "--pgd_restarts",
        type=int,
        default=1,
        help="Number of random restarts for PGD (max over restarts).",
    )

    return parser.parse_args()


def _parse_ratios(ratios: str) -> List[float]:
    items = [r.strip() for r in ratios.split(",") if r.strip()]
    parsed: List[float] = []
    for item in items:
        parsed.append(float(item))
    return parsed


def _maybe_import_robustbench():
    try:
        from robustbench.utils import load_model  # type: ignore

        return load_model
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "robustbench is required. Install with: pip install robustbench"
        ) from e


def _maybe_import_autoattack():
    try:
        from autoattack import AutoAttack  # type: ignore

        return AutoAttack
    except Exception as e:  # pragma: no cover
        raise RuntimeError("autoattack is required. Install with: pip install autoattack") from e


@torch.no_grad()
def accuracy(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    logits = model(x)
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


def pgd_linf(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    restarts: int,
) -> torch.Tensor:
    model.eval()
    best_adv = x.detach().clone()
    best_loss = torch.full((x.shape[0],), -1e9, device=x.device)

    for _ in range(restarts):
        x_adv = x.detach() + torch.empty_like(x).uniform_(-eps, eps)
        x_adv = x_adv.clamp(0.0, 1.0)

        for _ in range(steps):
            x_adv.requires_grad_(True)
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y, reduction="none")
            grad = torch.autograd.grad(loss.sum(), x_adv, retain_graph=False, create_graph=False)[0]
            x_adv = x_adv.detach() + alpha * grad.sign()
            x_adv = torch.max(torch.min(x_adv, x + eps), x - eps)
            x_adv = x_adv.clamp(0.0, 1.0)

        with torch.no_grad():
            final_loss = F.cross_entropy(model(x_adv), y, reduction="none")
            improved = final_loss > best_loss
            best_loss[improved] = final_loss[improved]
            best_adv[improved] = x_adv[improved]

    return best_adv.detach()


@dataclass
class DDIMPurifier:
    unet: torch.nn.Module
    scheduler: DDIMScheduler
    purify_t: int
    num_inference_steps: int
    eta: float

    @torch.no_grad()
    def __call__(self, x01: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Purify a batch of images.

        Args:
            x01: input images in [0, 1]

        Returns:
            purified images in [0, 1]
        """
        # Convert to diffusion model space [-1, 1]
        x = (x01 * 2.0 - 1.0).clamp(-1.0, 1.0)

        # Setup timesteps
        self.scheduler.set_timesteps(self.num_inference_steps, device=x.device)
        timesteps = self.scheduler.timesteps
        if not isinstance(timesteps, torch.Tensor):
            timesteps = torch.tensor(timesteps, device=x.device)

        # Subset to start from <= purify_t
        timesteps = timesteps[timesteps <= int(self.purify_t)]
        if timesteps.numel() == 0:
            raise ValueError(f"No scheduler timesteps <= purify_t={self.purify_t}. Try increasing ddim_steps.")

        t_start = timesteps[0]
        noise = torch.randn_like(x, generator=generator)
        sample = self.scheduler.add_noise(x, noise, t_start)

        for t in timesteps:
            model_in = self.scheduler.scale_model_input(sample, t)
            model_out = self.unet(model_in, t).sample
            sample = self.scheduler.step(model_out, t, sample, eta=self.eta, generator=generator).prev_sample

        # Convert back to [0, 1]
        out = (sample / 2.0 + 0.5).clamp(0.0, 1.0)
        return out


def load_unet_for_model_path(model_path: str, device: torch.device) -> torch.nn.Module:
    subfolder = "unet" if os.path.isdir(os.path.join(model_path, "unet")) else None
    unet = UNet2DModel.from_pretrained(model_path, subfolder=subfolder)
    return unet.to(device).eval()


def load_pruned_unet(pruned_model_dir: str, device: torch.device) -> torch.nn.Module:
    ckpt = os.path.join(pruned_model_dir, "pruned", "unet_pruned.pth")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Missing pruned UNet checkpoint: {ckpt}")
    unet = torch.load(ckpt, map_location=device)
    return unet.to(device).eval()


def ensure_pruned_model(
    ratio: float,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[str, torch.nn.Module]:
    """Return (model_path_for_scheduler, unet_module)."""

    if ratio <= 0:
        return args.base_model_path, load_unet_for_model_path(args.base_model_path, device)

    ratio_tag = ("%.4f" % ratio).rstrip("0").rstrip(".")
    save_path = os.path.join(args.pruned_root, f"pruned_{args.pruner}_r{ratio_tag}")
    os.makedirs(args.pruned_root, exist_ok=True)

    need_prune = args.force_prune or not os.path.isdir(save_path) or not os.path.isfile(
        os.path.join(save_path, "pruned", "unet_pruned.pth")
    )
    if need_prune:
        from ddpm_prune import main as prune_main

        prune_args = argparse.Namespace(
            dataset=args.prune_dataset,
            model_path=args.base_model_path,
            save_path=save_path,
            pruning_ratio=ratio,
            batch_size=args.prune_batch_size,
            device=str(device),
            pruner=args.pruner,
            thr=args.prune_thr,
        )
        prune_main(prune_args)

    return save_path, load_pruned_unet(save_path, device)


def get_cifar10_test_loader(batch_size: int, num_samples: int) -> DataLoader:
    transform = Compose([ToTensor()])
    ds = CIFAR10(root="./data", train=False, download=True, transform=transform)
    n = min(num_samples, len(ds))
    subset = Subset(ds, list(range(n)))
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=2)


def stack_loader(loader: DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    for x, y in loader:
        xs.append(x.to(device))
        ys.append(y.to(device))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def run_eval_for_ratio(
    ratio: float,
    args: argparse.Namespace,
    clf: torch.nn.Module,
    device: torch.device,
) -> dict:
    model_path, unet = ensure_pruned_model(ratio, args, device)

    purifier: Optional[DDIMPurifier] = None
    if args.purify:
        scheduler = DDIMScheduler.from_pretrained(model_path, subfolder="scheduler")
        purifier = DDIMPurifier(
            unet=unet,
            scheduler=scheduler,
            purify_t=args.purify_t,
            num_inference_steps=args.ddim_steps,
            eta=args.ddim_eta,
        )

    loader = get_cifar10_test_loader(args.batch_size, args.num_samples)

    # Clean acc
    clean_correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = clf(x).argmax(dim=1)
            clean_correct += (pred == y).sum().item()
            total += y.numel()
    clean_acc = clean_correct / total

    # Attack
    if args.attack == "pgd":
        adv_correct = 0
        adv_pur_correct = 0
        total = 0
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed)

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            x_adv = pgd_linf(
                clf,
                x,
                y,
                eps=float(args.eps),
                alpha=float(args.pgd_alpha),
                steps=int(args.pgd_steps),
                restarts=int(args.pgd_restarts),
            )
            with torch.no_grad():
                pred_adv = clf(x_adv).argmax(dim=1)
                adv_correct += (pred_adv == y).sum().item()

            if purifier is not None:
                x_pur = purifier(x_adv, generator=gen)
                with torch.no_grad():
                    pred_pur = clf(x_pur).argmax(dim=1)
                    adv_pur_correct += (pred_pur == y).sum().item()

            total += y.numel()

        adv_acc = adv_correct / total
        pur_acc = (adv_pur_correct / total) if purifier is not None else None

    else:
        # AutoAttack works best on a stacked tensor.
        AutoAttack = _maybe_import_autoattack()
        x_all, y_all = stack_loader(loader, device)
        adversary = AutoAttack(clf, norm="Linf", eps=float(args.eps), version="standard", device=device)
        x_adv = adversary.run_standard_evaluation(x_all, y_all, bs=args.batch_size)

        adv_acc = accuracy(clf, x_adv, y_all)

        pur_acc = None
        if purifier is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(args.seed)
            x_pur = purifier(x_adv, generator=gen)
            pur_acc = accuracy(clf, x_pur, y_all)

    return {
        "ratio": ratio,
        "pruner": args.pruner,
        "attack": args.attack,
        "eps": float(args.eps),
        "pgd_steps": int(args.pgd_steps) if args.attack == "pgd" else "",
        "pgd_alpha": float(args.pgd_alpha) if args.attack == "pgd" else "",
        "num_samples": int(args.num_samples),
        "purify": bool(args.purify),
        "purify_t": int(args.purify_t) if args.purify else "",
        "ddim_steps": int(args.ddim_steps) if args.purify else "",
        "ddim_eta": float(args.ddim_eta) if args.purify else "",
        "clean_acc": float(clean_acc),
        "adv_acc_no_purify": float(adv_acc),
        "adv_acc_purified": float(pur_acc) if pur_acc is not None else "",
    }


def append_csv(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    write_header = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    args = parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True

    load_model = _maybe_import_robustbench()
    clf = load_model(model_name=args.classifier, dataset="cifar10", threat_model="Linf")
    clf = clf.to(device).eval()

    ratios = _parse_ratios(args.ratios)

    rows: List[dict] = []
    for ratio in ratios:
        row = run_eval_for_ratio(ratio, args, clf, device)
        rows.append(row)
        append_csv(args.results_csv, [row])
        print(
            f"ratio={ratio} clean={row['clean_acc']:.4f} adv={row['adv_acc_no_purify']:.4f} purified={row['adv_acc_purified']}"
        )


if __name__ == "__main__":
    main()
