from __future__ import annotations

import io

import pytest
from PIL import Image


def png_bytes(width: int, height: int, mode: str = "RGB", color=(200, 30, 30, 255)) -> bytes:
    img = Image.new(mode, (width, height), color if mode == "RGBA" else color[:3])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def sample_png() -> bytes:
    return png_bytes(64, 48)
