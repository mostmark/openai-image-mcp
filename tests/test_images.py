from __future__ import annotations

import io

import pytest
from PIL import Image

from conftest import png_bytes
from openai_image_mcp.images import (
    ImageRequestError,
    build_output_path,
    make_preview,
    resolve_size,
    slugify,
    validate_background,
)


@pytest.mark.parametrize(
    "preset, expected",
    [("square", "1024x1024"), ("landscape", "1536x1024"), ("portrait", "1024x1536"),
     ("hero", "1920x1088"), ("banner", "1536x512"), ("auto", "auto"), ("Hero", "1920x1088")],
)
def test_presets_resolve(preset, expected):
    resolved = resolve_size(preset)
    assert resolved.final == expected
    assert not resolved.was_adjusted


@pytest.mark.parametrize(
    "raw, expected",
    [("1200x630", "1200x624"), ("1000x700", "1008x704"), ("1024x1024", "1024x1024"),
     ("100x100", "256x256"), ("1023 X 1025", "1024x1024")],
)
def test_explicit_size_rounds_to_16_with_minimum(raw, expected):
    resolved = resolve_size(raw)
    assert resolved.final == expected
    assert resolved.requested == raw.strip()


def test_size_adjustment_is_reported():
    assert resolve_size("1000x700").was_adjusted
    assert not resolve_size("1024x1024").was_adjusted


def test_aspect_ratio_outside_1_3_to_3_1_is_rejected():
    with pytest.raises(ImageRequestError, match="aspect ratio"):
        resolve_size("3000x900")  # rounds to 3008x896 = 3.36:1
    with pytest.raises(ImageRequestError, match="aspect ratio"):
        resolve_size("900x3000")
    assert resolve_size("3000x1000").final == "3008x1008"  # 2.98:1 is fine


def test_dimension_over_3840_is_rejected():
    with pytest.raises(ImageRequestError, match="3840"):
        resolve_size("4000x2000")


def test_garbage_size_is_rejected_with_presets_listed():
    with pytest.raises(ImageRequestError, match="square"):
        resolve_size("huge")


def test_transparent_jpeg_is_rejected():
    with pytest.raises(ImageRequestError, match="png.*webp|webp.*png"):
        validate_background("transparent", "jpeg")
    validate_background("transparent", "png")
    validate_background("transparent", "webp")
    validate_background("opaque", "jpeg")


def test_slugify_takes_first_six_words():
    prompt = "A cosy cabin, in the woods at dusk with warm light!"
    assert slugify(prompt) == "a-cosy-cabin-in-the-woods"
    assert slugify("???") == "image"


def test_build_output_path_uses_prompt_slug_and_timestamp(tmp_path):
    path = build_output_path(tmp_path, "Red fox in snow", "png")
    assert path.parent == tmp_path
    assert path.name.startswith("red-fox-in-snow-")
    assert path.suffix == ".png"
    assert tmp_path.is_dir()


def test_build_output_path_never_overwrites(tmp_path):
    first = build_output_path(tmp_path, "x", "png", filename="logo")
    assert first.name == "logo.png"
    first.write_bytes(b"1")
    second = build_output_path(tmp_path, "x", "png", filename="logo")
    assert second.name == "logo-2.png"
    second.write_bytes(b"2")
    third = build_output_path(tmp_path, "x", "png", filename="logo.png")
    assert third.name == "logo-3.png"


def test_build_output_path_collides_on_sidecar_too(tmp_path):
    (tmp_path / "logo.json").write_text("{}")
    assert build_output_path(tmp_path, "x", "webp", filename="logo").name == "logo-2.webp"


def test_preview_downscales_longest_side_to_512():
    preview = make_preview(png_bytes(2048, 1024))
    with Image.open(io.BytesIO(preview)) as img:
        assert img.format == "JPEG"
        assert img.size == (512, 256)


def test_preview_does_not_upscale_and_flattens_alpha():
    preview = make_preview(png_bytes(300, 200, mode="RGBA", color=(0, 0, 0, 0)))
    with Image.open(io.BytesIO(preview)) as img:
        assert img.size == (300, 200)
        assert img.mode == "RGB"
        assert img.getpixel((10, 10)) == (255, 255, 255)  # transparent -> white
