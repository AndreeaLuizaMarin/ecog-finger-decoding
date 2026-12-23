"""Render matplotlib animations to MP4 with ffmpeg, and cut GIF excerpts from them."""

from __future__ import annotations

import multiprocessing as mp
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg

Build = Callable[[], tuple]  # returns a figure and update(frame_index)
FFMPEG = ["ffmpeg", "-y", "-loglevel", "error"]


def _render_chunk(build: Build, frames: np.ndarray, path: str, fps: int, crf: int) -> None:
    fig, update = build()
    canvas = FigureCanvasAgg(fig)
    w, h = canvas.get_width_height()
    source = f"-f rawvideo -pix_fmt rgba -s {w}x{h} -r {fps} -i -".split()
    codec = f"-c:v libx264 -preset veryfast -crf {crf} -pix_fmt yuv420p".split()
    proc = subprocess.Popen([*FFMPEG, *source, *codec, path], stdin=subprocess.PIPE)
    for i in frames:
        update(int(i))
        canvas.draw()
        proc.stdin.write(canvas.buffer_rgba())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on {path}")


def render_mp4(build: Build, n_frames: int, path: Path, jobs: int = 2, fps: int = 25, crf: int = 22) -> Path:
    """Draw the frames in ``jobs`` processes and join the parts. Without "fork" (on Windows) one process draws them."""
    path = Path(path)
    if "fork" not in mp.get_all_start_methods():
        jobs = 1
    chunks = [c for c in np.array_split(np.arange(n_frames), max(1, jobs)) if len(c)]
    with tempfile.TemporaryDirectory() as tmp:
        parts = [str(Path(tmp) / f"part{i:02d}.mp4") for i in range(len(chunks))]
        if len(chunks) == 1:
            _render_chunk(build, chunks[0], parts[0], fps, crf)
        else:
            ctx = mp.get_context("fork")
            procs = [ctx.Process(target=_render_chunk, args=(build, c, p, fps, crf)) for c, p in zip(chunks, parts)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
                if p.exitcode != 0:
                    raise RuntimeError("a render process failed")
        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{Path(p).as_posix()}'\n" for p in parts))
        source = ["-f", "concat", "-safe", "0", "-i", str(listing)]
        subprocess.run([*FFMPEG, *source, "-c", "copy", "-movflags", "+faststart", str(path)], check=True)
    return path


def gif_excerpt(mp4: Path, gif: Path, start_s: float, seconds: float, fps: int = 10, width: int = 560) -> Path:
    """Cut a GIF from a video, with a colour palette of its own to keep it small."""
    palette = Path(gif).with_suffix(".palette.png")
    scale = f"fps={fps},scale={width}:-1:flags=lanczos"
    clip = ["-ss", str(start_s), "-t", str(seconds), "-i", str(mp4)]
    make_palette = f"{scale},palettegen=max_colors=128:stats_mode=diff"
    use_palette = f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    subprocess.run([*FFMPEG, *clip, "-vf", make_palette, str(palette)], check=True)
    subprocess.run([*FFMPEG, *clip, "-i", str(palette), "-lavfi", use_palette, str(gif)], check=True)
    palette.unlink()
    return Path(gif)
