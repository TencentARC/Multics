"""SolarWM SGF objectives, with one complete multiplayer scene per batch item."""

import torch


def generated_mask(x):
    if x.ndim != 6 or x.shape[3] < 2:
        raise ValueError("Expected [B,P,C,T,H,W] with generated positions")
    mask = torch.ones(
        (x.shape[0], 1, 1, x.shape[3], 1, 1), device=x.device, dtype=torch.bool
    )
    mask[:, :, :, 0] = False
    return mask.expand_as(x)


def finite(*values):
    if not all(bool(torch.isfinite(x).all()) for x in values):
        raise FloatingPointError("Non-finite SGF input")


def scene_mean(value, mask):
    dims = tuple(range(1, value.ndim))
    return torch.where(mask, value, 0.0).sum(dims, keepdim=True) / mask.sum(
        dims, keepdim=True
    ).clamp_min(1)


def student_loss(output, real, fake):
    finite(output, real, fake)
    y = output.float()
    valid = generated_mask(y)
    with torch.no_grad():
        scale = scene_mean((y.detach() - real.float()).abs(), valid)
        grad = torch.where(
            valid, (fake.float() - real.float()) / scale.clamp_min(1e-8), 0.0
        )
        finite(grad)
        target = y.detach() - grad
    loss = 0.5 * scene_mean((y - target).square(), valid).mean()
    return loss, {
        "dmd_gradient_abs": grad.abs().mean().item(),
        "dmd_scale": scale.mean().item(),
    }


def critic_loss(prediction, generated, noise):
    finite(prediction, generated, noise)
    target = noise.float() - generated.detach().float()
    return scene_mean(
        (prediction.float() - target).square(), generated_mask(prediction)
    ).mean()


def score_sigma(generator, device):
    raw = torch.randint(1000, (), generator=generator, device=device).float() / 1000
    return (5 * raw / (1 + 4 * raw)).clamp(0.02, 0.98)
