"""Size handling, file naming, sidecar metadata, and preview generation.

Nothing in this module talks to the network, so it is fully unit-testable.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

# Preset name -> "WIDTHxHEIGHT" (or "auto", passed straight through to the API).
SIZE_PRESETS: dict[str, str] = {
    "square": "1024x1024",
    "landscape": "1536x1024",
    "portrait": "1024x1536",
    "hero": "1920x1088",
    "banner": "1536x512",
    "auto": "auto",
}

SIZE_STEP = 16
MIN_DIMENSION = 256
MAX_DIMENSION = 3840
MAX_ASPECT = 3.0  # 3:1 .. 1:3
PREVIEW_MAX_SIDE = 512
PREVIEW_JPEG_QUALITY = 80

MAX_PREVIEW_SIDE = 2048

INLINE_IMAGE_FORMATS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}
MAX_INLINE_IMAGE_BYTES = 20 * 1024 * 1024

MIME_TYPES = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}

_SIZE_RE = re.compile(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$")


class ImageRequestError(ValueError):
    """A request that can be rejected before touching the API."""


@dataclass(frozen=True)
class ResolvedSize:
    requested: str  # what the caller asked for ("hero", "1000x700", ...)
    final: str  # what is sent to the API ("1920x1088", "1008x704", "auto")

    @property
    def was_adjusted(self) -> bool:
        return self.requested != self.final and self.requested not in SIZE_PRESETS


def _round_dimension(value: int) -> int:
    rounded = (value + SIZE_STEP // 2) // SIZE_STEP * SIZE_STEP
    return max(MIN_DIMENSION, rounded)


def resolve_size(size: str) -> ResolvedSize:
    """Turn a preset or explicit ``WIDTHxHEIGHT`` into the size sent to the API.

    Explicit dimensions are rounded to the nearest multiple of 16 (min 256).
    Raises :class:`ImageRequestError` if the rounded size is out of bounds.
    """
    key = (size or "").strip()
    if key.lower() in SIZE_PRESETS:
        return ResolvedSize(requested=key.lower(), final=SIZE_PRESETS[key.lower()])

    match = _SIZE_RE.match(key)
    if not match:
        presets = ", ".join(SIZE_PRESETS)
        raise ImageRequestError(
            f"Invalid size {size!r}. Use a preset ({presets}) or WIDTHxHEIGHT such as 1200x630."
        )

    width = _round_dimension(int(match.group(1)))
    height = _round_dimension(int(match.group(2)))
    final = f"{width}x{height}"

    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise ImageRequestError(
            f"Size {size} rounds to {final}, but neither dimension may exceed {MAX_DIMENSION}px."
        )
    ratio = width / height
    if ratio > MAX_ASPECT or ratio < 1 / MAX_ASPECT:
        raise ImageRequestError(
            f"Size {size} rounds to {final}, whose aspect ratio ({ratio:.2f}:1) is outside "
            f"the supported range of 1:3 to 3:1."
        )
    return ResolvedSize(requested=key, final=final)


def validate_background(background: str, output_format: str) -> None:
    """Transparent output needs an alpha channel, which JPEG cannot carry."""
    if background == "transparent" and output_format == "jpeg":
        raise ImageRequestError(
            "Transparent output requires output_format 'png' or 'webp'; JPEG has no alpha channel. "
            "Either set output_format='png' or use background='opaque'/'auto'."
        )


def slugify(text: str, max_words: int = 6, max_length: int = 60) -> str:
    """Lowercase, ASCII-safe slug of the first ``max_words`` words of ``text``."""
    words = re.findall(r"[A-Za-z0-9]+", text)
    slug = "-".join(w.lower() for w in words[:max_words])
    slug = slug[:max_length].strip("-")
    return slug or "image"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def unique_path(directory: Path, stem: str, extension: str) -> Path:
    """Return ``directory/stem.extension``, appending ``-2``, ``-3``, ... if taken.

    Both the image and its ``.json`` sidecar are checked so a pair is never split.
    """
    candidate = directory / f"{stem}.{extension}"
    counter = 2
    while candidate.exists() or candidate.with_suffix(".json").exists():
        candidate = directory / f"{stem}-{counter}.{extension}"
        counter += 1
    return candidate


def build_output_path(
    directory: Path, prompt: str, extension: str, filename: str | None = None
) -> Path:
    """Pick the file name for a new image, creating the directory if needed."""
    directory.mkdir(parents=True, exist_ok=True)
    if filename:
        stem = Path(filename).name  # strip any directory components
        stem = re.sub(r"\.(png|jpe?g|webp)$", "", stem, flags=re.IGNORECASE)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-.") or "image"
    else:
        stem = f"{slugify(prompt)}-{_timestamp()}"
    return unique_path(directory, stem, extension)


def make_preview(image_bytes: bytes, max_side: int = PREVIEW_MAX_SIDE) -> bytes:
    """Downscale to at most ``max_side`` on the longest edge and encode as JPEG."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img.load()
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            img = background
        elif img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail((max_side, max_side))  # never upscales
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=PREVIEW_JPEG_QUALITY, optimize=True)
        return buffer.getvalue()


def decode_inline_image(raw: str, label: str = "Inline image") -> tuple[bytes, str]:
    """Decode a base64 string or ``data:`` URL into ``(bytes, file extension)``.

    The real format is read from the decoded data, never from the ``data:`` prefix.
    """
    text = (raw or "").strip()
    if text[:5].lower() == "data:":
        header, separator, text = text.partition(",")
        if not separator or not header.lower().endswith(";base64"):
            raise ImageRequestError(f"{label} is a data: URL, but not a base64-encoded one.")
    text = "".join(text.split())
    if len(text) > MAX_INLINE_IMAGE_BYTES * 4 // 3 + 4:
        raise ImageRequestError(
            f"{label} is larger than {MAX_INLINE_IMAGE_BYTES // (1024 * 1024)} MB."
        )
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageRequestError(f"{label} is not valid base64.") from exc
    try:
        with Image.open(io.BytesIO(data), formats=list(INLINE_IMAGE_FORMATS)) as img:
            extension = INLINE_IMAGE_FORMATS[img.format or ""]
            img.verify()
    except Exception as exc:  # Pillow raises many different types for broken data
        raise ImageRequestError(f"{label} is not a readable png, jpeg or webp image.") from exc
    return data, extension


def image_dimensions(image_bytes: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(image_bytes)) as img:
        return img.size


@dataclass
class SavedImage:
    path: Path
    sidecar_path: Path
    width: int
    height: int
    preview_jpeg: bytes


def save_image(
    image_bytes: bytes,
    *,
    output_dir: Path,
    prompt: str,
    extension: str,
    filename: str | None,
    metadata: dict[str, Any],
    preview_max_side: int = PREVIEW_MAX_SIDE,
) -> SavedImage:
    """Write the image and its ``.json`` sidecar, and build the preview."""
    path = build_output_path(output_dir, prompt, extension, filename)
    width, height = image_dimensions(image_bytes)
    path.write_bytes(image_bytes)

    sidecar = path.with_suffix(".json")
    record = {
        "file": path.name,
        "prompt": prompt,
        **metadata,
        "final_size": f"{width}x{height}",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    sidecar.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    return SavedImage(
        path=path.resolve(),
        sidecar_path=sidecar.resolve(),
        width=width,
        height=height,
        preview_jpeg=make_preview(image_bytes, preview_max_side),
    )


def list_images(output_dir: Path) -> list[dict[str, Any]]:
    """Describe every image in ``output_dir`` (dimensions, KB, prompt from sidecar)."""
    if not output_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(output_dir.iterdir()):
        if path.suffix.lower().lstrip(".") not in ("png", "jpg", "jpeg", "webp"):
            continue
        entry: dict[str, Any] = {
            "path": str(path.resolve()),
            "size_kb": round(path.stat().st_size / 1024, 1),
            "width": None,
            "height": None,
            "prompt": None,
            "created_at": None,
        }
        try:
            with Image.open(path) as img:
                entry["width"], entry["height"] = img.size
        except Exception:  # unreadable or not really an image
            pass
        sidecar = path.with_suffix(".json")
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                entry["prompt"] = meta.get("prompt")
                entry["created_at"] = meta.get("created_at")
            except (OSError, ValueError):
                pass
        entries.append(entry)
    return entries
