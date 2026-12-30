"""Export player videos and a two-row grid with predictions above references."""

import hashlib
from contextlib import ExitStack
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def output_names(index, players):
    if int(index) < 0 or players < 1:
        raise ValueError("Invalid output index or player count")
    tags = (
        ["playerA", "playerB"]
        if players == 2
        else [f"player{p + 1:02d}" for p in range(players)]
    )
    return [f"video{int(index)}_{tag}.mp4" for tag in tags] + [
        f"video{int(index)}_grid.mp4"
    ]


def frame_grid(generated, reference, border=1):
    generated, reference = np.asarray(generated), np.asarray(reference)
    if (
        generated.shape != reference.shape
        or generated.ndim != 4
        or generated.shape[-1] != 3
    ):
        raise ValueError("Grid requires matching [P,H,W,3] RGB images")
    players, height, width, _ = generated.shape
    canvas = np.zeros(
        (2 * height + border, players * width + (players - 1) * border, 3),
        dtype=np.uint8,
    )
    for row, images in enumerate((generated, reference)):
        for player, frame in enumerate(images):
            y, x = row * (height + border), player * (width + border)
            canvas[y : y + height, x : x + width] = frame
    return canvas


def decode_reference(vae, latents, device):
    import torch

    with torch.inference_mode():
        frames = vae.decode(
            latents, device=device, tiled=True, tile_size=(34, 34), tile_stride=(18, 16)
        )
        # Match tensor_bchw_to_pil_list: float before scaling and conversion.
        pixels = ((frames.float().clamp(-1, 1) + 1) * 127.5).clamp(0, 255).byte()
        return pixels.permute(2, 0, 3, 4, 1).cpu().numpy()


class WanResultWriter:
    def __init__(self, directory, index, reference, fps=20, write_players=True):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.reference = reference
        self.names = output_names(index, reference.shape[1])
        self.position = 0
        self.stack = ExitStack()
        try:
            self.players = (
                [
                    self.stack.enter_context(
                        imageio.get_writer(
                            self.directory / name,
                            fps=fps,
                            quality=5,
                            ffmpeg_params=["-threads", "2", "-movflags", "+faststart"],
                        )
                    )
                    for name in self.names[:-1]
                ]
                if write_players
                else []
            )
            # Keep imageio's default macro-block resizing, as WAN save_video does.
            self.grid = self.stack.enter_context(
                imageio.get_writer(
                    self.directory / self.names[-1],
                    fps=fps,
                    quality=5,
                    ffmpeg_params=["-threads", "2", "-movflags", "+faststart"],
                )
            )
        except BaseException:
            self.stack.close()
            raise

    def append(self, generated):
        if self.position >= len(self.reference):
            raise ValueError("Generated video exceeds reference length")
        for writer, frame in zip(self.players, generated):
            writer.append_data(frame)
        self.grid.append_data(frame_grid(generated, self.reference[self.position]))
        self.position += 1

    def close(self):
        self.stack.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        if exc_type is None and self.position != len(self.reference):
            raise ValueError(
                f"Incomplete video: {self.position}/{len(self.reference)} frames"
            )


def video_inventory(directory, index, players, frames, fps=20):
    records = []
    for name in output_names(index, players):
        path = Path(directory) / name
        with imageio.get_reader(path, "ffmpeg") as reader:
            meta = reader.get_meta_data()
            count = reader.count_frames()
        if count != frames or abs(meta["fps"] - fps) > 0.01:
            raise ValueError(f"Unexpected video length or FPS: {path}: {count}, {meta}")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        records.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "frames": count,
                "fps": meta["fps"],
                "size": list(meta["size"]),
            }
        )
    return records
