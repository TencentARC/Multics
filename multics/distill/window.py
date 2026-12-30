"""Apply teacher and critic scores over the full player window."""

from ..models.hier_masks import (
    build_stage2_hier_flex_block_mask,
    build_stage2_hier_self_attn_mask,
    get_temporal_block_causal_mask,
)


def make_masks(model, prepared, direct, device):
    frames, height, width = prepared["shape"]
    players = prepared["x"].shape[0]
    patches = height * width
    args = (
        players,
        frames,
        patches,
        model.num_groups,
        model.num_local_hub_tokens,
        model.num_global_hub_tokens,
        model.num_frame_per_block,
        model.local_attn_size,
        prepared["labels"],
        prepared["active"],
        direct,
        device,
    )
    kw = dict(
        membership=prepared["membership"],
        global_only=prepared["global_only"],
        hier_no_local_hub=model.hier_no_local_hub,
    )
    sparse = prepared["x"].is_cuda
    if sparse:
        base, _, _ = build_stage2_hier_flex_block_mask(*args, **kw)
    else:
        # Only the tiny CPU oracle is dense; never allocate S*S on production GPUs.
        base = build_stage2_hier_self_attn_mask(*args, **kw)
    frame = get_temporal_block_causal_mask(
        frames, model.num_frame_per_block, model.local_attn_size, device
    )
    mask = base
    keyboard = frame.repeat_interleave(patches, 0).repeat_interleave(12, 1)
    return mask, frame, keyboard


def window_forward(
    model, noisy, timestep, context, *, mouse, keyboard, camera_pose, **metadata
):
    """Called *inside* root forward; each block is invoked through its wrapper."""

    def prepare(x, t):
        return model.forward(
            x,
            t,
            context,
            mouse=mouse,
            keyboard=keyboard,
            camera_pose=camera_pose,
            prepare_only=True,
            **metadata,
        )

    noisy_features = prepare(noisy, timestep)
    frames, h, w = noisy_features["shape"]
    data = noisy_features.copy()
    masks = {
        direct: make_masks(model, noisy_features, direct, noisy.device)
        for direct in {bool(b.hier_direct_enabled) for b in model.blocks}
    }
    x, hub = data["x"], data["hub"]
    for block in model.blocks:
        x, hub = block(
            x,
            data["context"],
            data["mouse"],
            data["keyboard"],
            data["t_mod"],
            data["freqs"],
            "diffusion_forcing",
            x_hub=hub,
            grid_hw=(h, w),
            camera_pose=camera_pose,
            sgf_masks=masks[bool(block.hier_direct_enabled)],
        )
    return model.unpatchify(model.head(x, data["t_head"]), (frames, h, w))
