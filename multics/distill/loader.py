"""Load a complete Multics teacher, optionally with a streaming VAE."""

from pathlib import Path

import torch

from ..checkpoint import build_dit, load_complete_state_dict, stage2_options
from ..inference import _load_dit_checkpoint_state
from ..models import ModelManager
from ..models.wan_video_dit import prepare_hier_local_hub_state_dict_for_load
from ..pipelines.wan_video_Nplayers import WanVideoNPlayersPipeline


def load_hier_pipeline(args, *, device, dtype=torch.bfloat16, load_vae=True):
    pipe = WanVideoNPlayersPipeline(device=device, torch_dtype=dtype)
    pipe.num_players = args.num_players
    pipe.enable_stage2(**stage2_options(args))
    pipe.dit = build_dit(args)
    weights, _ = _load_dit_checkpoint_state(args.ckpt_path)
    if not args.hier_no_local_hub:
        weights, _ = prepare_hier_local_hub_state_dict_for_load(
            weights,
            target_mode=args.hier_local_hub_mode,
            target_num_groups=pipe.dit.num_groups,
            target_num_local_hub_tokens=pipe.dit.num_local_hub_tokens,
            model_dim=pipe.dit.dim,
        )
    load_complete_state_dict(pipe.dit, weights, dtype=dtype)
    del weights
    pipe.num_transformer_blocks = len(pipe.dit.blocks)
    if load_vae:
        manager = ModelManager(torch_dtype=dtype, device="cpu")
        vae = Path(args.wan_model_root) / "Wan2.2-TI2V-5B" / "Wan2.2_VAE.pth"
        manager.load_model(str(vae))
        pipe.vae = manager.fetch_model("wan_video_vae")
        if pipe.vae is None:
            raise RuntimeError(f"Could not load Wan2.2 VAE from {vae}")
        pipe.vae.eval()
    pipe.to(device=device, dtype=dtype)
    return pipe
