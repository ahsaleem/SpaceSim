"""Texture lookup by bare filename, and a GL texture cache loaded with Pillow."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import moderngl
from PIL import Image

from spacesim.paths import TEXTURE_DIR

log = logging.getLogger(__name__)

# Largest texture edge we upload. earth_night.jpg is 13500 px wide (~370 MB with mipmaps and
# ~4 s to decode); 4096 matches earth_day.jpg and keeps integrated GPUs comfortable.
_MAX_EDGE = 4096


def resolve_texture(name: str | None, search_dirs: list[Path]) -> Path | None:
    """First existing ``dir / name`` in ``search_dirs``; None for a missing file or None."""
    if not name:
        return None
    for d in search_dirs:
        p = Path(d) / name
        if p.is_file():
            return p
    return None


def _load_rgb(path: Path, max_edge: int) -> Image.Image:
    with warnings.catch_warnings():
        # Our own large assets trip Pillow's decompression-bomb heuristic.
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        img = Image.open(path)
        w, h = img.size
        if max(w, h) > max_edge:
            k = max_edge / max(w, h)
            img.draft("RGB", (round(w * k), round(h * k)))  # cheap JPEG downscale on decode
        img = img.convert("RGB")
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


class TextureCache:
    """Loads textures on first use and caches both hits and misses."""

    def __init__(self, ctx: moderngl.Context, search_dirs: list[Path] | None = None) -> None:
        self.ctx = ctx
        self.search_dirs = (
            list(search_dirs) if search_dirs is not None else [TEXTURE_DIR]
        )
        self._cache: dict[str, moderngl.Texture | None] = {}

    def get(self, name: str | None) -> moderngl.Texture | None:
        if not name:
            return None
        if name not in self._cache:
            self._cache[name] = self._load(name)
        return self._cache[name]

    def _load(self, name: str) -> moderngl.Texture | None:
        path = resolve_texture(name, self.search_dirs)
        if path is None:
            log.warning("texture %r not found in %s", name, [str(d) for d in self.search_dirs])
            return None
        max_edge = min(_MAX_EDGE, int(self.ctx.info["GL_MAX_TEXTURE_SIZE"]))
        try:
            img = _load_rgb(path, max_edge)
        except OSError as exc:
            log.warning("texture %r could not be loaded: %s", name, exc)
            return None
        tex = self.ctx.texture(img.size, 3, img.tobytes())
        tex.repeat_y = False  # no bleeding across the poles; u still wraps at the seam
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return tex
