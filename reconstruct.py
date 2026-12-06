"""Synthetic phase-diverse image reconstruction with PyTorch (CPU)."""
import argparse
import json
from pathlib import Path
import struct
import zlib

import torch
import torch.nn.functional as F


def grid(size):
    t = torch.arange(size, dtype=torch.float32) - size // 2
    return torch.meshgrid(t, t, indexing="ij")


def point_spread_function(size, defocus):
    """Intensity PSF from a circular pupil with a specified phase in radians."""
    y, x = grid(size)
    x, y = x / (size / 4), y / (size / 4)
    r2 = x.square() + y.square()
    phase = (
        defocus * (2 * r2 - 1)
        + 0.25 * (6 * r2.square() - 6 * r2 + 1)
        + 0.40 * (x.square() - y.square())
    )
    pupil = (r2 <= 1) * torch.exp(1j * phase)
    psf = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(pupil))).abs().square()
    return psf / psf.sum()


def synthetic_object(size):
    """Two disks, a set of bars and two compact sources on a dark field."""
    y, x = (v / size for v in grid(size))
    a = 0.68 * (((x + 0.19).square() + (y + 0.17).square()) < 0.11**2)
    b = 0.95 * (((x - 0.18).square() + (y - 0.14).square()) < 0.085**2)
    bars = 0.64 * ((y + 0.16).abs() < 0.08) * ((x - 0.14).abs() < 0.14)
    bars = bars * (torch.cos(2 * torch.pi * 17 * (x - 0.14)) >= 0)
    spots = 0.95 * torch.exp(-((x + 0.23).square() + (y - 0.18).square()) / 0.015**2)
    spots += 0.85 * torch.exp(-((x + 0.14).square() + (y - 0.20).square()) / 0.020**2)
    return (a + b + bars + spots).clamp(0, 1)


def forward_model(image, transfer):
    """Periodic convolution for a stack of optical transfer functions."""
    return torch.fft.irfft2(transfer * torch.fft.rfft2(image), s=image.shape)


def total_variation(image):
    return (
        (image[1:, :] - image[:-1, :]).abs().mean()
        + (image[:, 1:] - image[:, :-1]).abs().mean()
    )


def reconstruct(observations, transfer, steps, tv_weight=0.004):
    """Recover only the image; optics and noise model are supplied, not fitted."""
    mean_frame = observations.mean(dim=0)
    estimate = torch.nn.Parameter(mean_frame.clamp(0, 1))
    optimizer = torch.optim.Adam([estimate], lr=0.035)

    def residual():
        return F.mse_loss(forward_model(estimate, transfer), observations)

    initial = residual().detach().item()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = residual() + tv_weight * total_variation(estimate)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            estimate.clamp_(0, 1)
    return estimate.detach(), initial, residual().detach().item()


def write_png(path, image):
    """Encode an 8-bit grayscale preview without a plotting dependency."""
    height, width = image.shape
    gray = (image.detach().clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    rows = b"".join(b"\x00" + row.tobytes() for row in gray)

    def chunk(label, payload):
        return (
            struct.pack(">I", len(payload))
            + label + payload
            + struct.pack(">I", zlib.crc32(label + payload) & 0xFFFFFFFF)
        )

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def run(size, steps, seed, output):
    torch.set_num_threads(1)
    random = torch.Generator().manual_seed(seed)
    reference = synthetic_object(size)
    psfs = torch.stack([point_spread_function(size, d) for d in (-0.8, 1.8)])
    transfer = torch.fft.rfft2(torch.fft.ifftshift(psfs, dim=(-2, -1)))
    clean = forward_model(reference, transfer)
    observations = clean + 0.02 * torch.randn(clean.shape, generator=random)
    estimate, initial, final = reconstruct(observations, transfer, steps)

    output.mkdir(parents=True, exist_ok=True)
    previews = {
        "object": reference,
        "observation_a": observations[0],
        "observation_b": observations[1],
        "reconstruction": estimate,
    }
    for name, image in previews.items():
        enlarged = image.repeat_interleave(3, dim=0).repeat_interleave(3, dim=1)
        write_png(output / f"{name}.png", enlarged)
    spacer = torch.full((size, 2), 0.35)
    panels = list(previews.values())
    comparison = torch.cat([panels[0], spacer, panels[1], spacer, panels[2], spacer, panels[3]], dim=1)
    write_png(output / "comparison.png", comparison.repeat_interleave(2, 0).repeat_interleave(2, 1))

    # Ground truth is used here for synthetic evaluation only, never by the optimizer.
    metrics = {
        "seed": seed,
        "size": size,
        "optimization_steps": steps,
        "initial_measurement_mse": initial,
        "final_measurement_mse": final,
        "mean_observation_vs_synthetic_truth_mse": F.mse_loss(observations.mean(0), reference).item(),
        "reconstruction_vs_synthetic_truth_mse": F.mse_loss(estimate, reference).item(),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64, help="even side length, 32–256")
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    if not 32 <= args.size <= 256 or args.size % 2 or args.steps < 1:
        parser.error("--size must be even and within 32–256; --steps must be positive")
    print(json.dumps(run(args.size, args.steps, args.seed, args.output), indent=2))


if __name__ == "__main__":
    main()
