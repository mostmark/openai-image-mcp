from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx2 as httpx
import openai
import pytest
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import TextContent
from PIL import Image as PILImage

from conftest import png_bytes
from openai_image_mcp import server
from openai_image_mcp.client import ImageAPIError, Settings, translate_error


class FakeImageClient:
    """Stands in for ImageClient; records calls and returns canned PNG bytes."""

    def __init__(self, settings: Settings, images: list[bytes] | None = None, error: Exception | None = None):
        self.settings = settings
        self.model = settings.model
        self.images = images or [png_bytes(1024, 1024)]
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    def generate(self, **kwargs):
        self.calls.append(("generate", kwargs))
        if self.error:
            raise self.error
        return self.images[: kwargs.get("n", 1)]

    def edit(self, **kwargs):
        self.calls.append(("edit", kwargs))
        if self.error:
            raise self.error
        return self.images[:1]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    settings = Settings(api_key="test", output_dir=tmp_path / "out", model="gpt-image-2")
    client = FakeImageClient(settings, images=[png_bytes(1024, 1024), png_bytes(1024, 1024)])
    server.configure(settings, client)  # type: ignore[arg-type]
    monkeypatch.chdir(tmp_path)
    return client


def test_generate_image_saves_file_sidecar_and_preview(fake, tmp_path):
    blocks = server.generate_image(prompt="A red fox in snow", size="1000x700", quality="low", filename="fox")

    assert fake.calls[0][1]["size"] == "1008x704"
    text_blocks = [b for b in blocks if isinstance(b, TextContent)]
    image_blocks = [b for b in blocks if isinstance(b, Image)]
    assert len(text_blocks) == 1 and len(image_blocks) == 1

    out = tmp_path / "out" / "fox.png"
    assert out.is_file()
    assert str(out.resolve()) in text_blocks[0].text
    assert "1024x1024" in text_blocks[0].text
    assert "rounded to 1008x704" in text_blocks[0].text
    assert "gpt-image-2" in text_blocks[0].text
    assert len(text_blocks[0].text) < 1000  # no pixel data in text

    meta = json.loads((tmp_path / "out" / "fox.json").read_text())
    assert meta["prompt"] == "A red fox in snow"
    assert meta["requested_size"] == "1000x700"
    assert meta["api_size"] == "1008x704"
    assert meta["final_size"] == "1024x1024"
    assert meta["quality"] == "low"
    assert "created_at" in meta

    preview = image_blocks[0].to_image_content()
    assert preview.mime_type == "image/jpeg"


def test_generate_image_with_n_produces_distinct_files(fake, tmp_path):
    blocks = server.generate_image(prompt="dots", n=2, filename="dots")
    assert len([b for b in blocks if isinstance(b, Image)]) == 2
    assert (tmp_path / "out" / "dots.png").is_file()
    assert (tmp_path / "out" / "dots-2.png").is_file()


def test_generate_image_rejects_transparent_jpeg_before_calling_api(fake):
    with pytest.raises(ToolError, match="png"):
        server.generate_image(prompt="logo", background="transparent", output_format="jpeg")
    assert fake.calls == []


def test_edit_image_passes_references_and_records_them(fake, tmp_path):
    ref = tmp_path / "brand.png"
    ref.write_bytes(png_bytes(64, 64))
    blocks = server.edit_image(prompt="hero in brand style", reference_paths=["brand.png"], filename="hero")

    kind, kwargs = fake.calls[0]
    assert kind == "edit"
    assert kwargs["reference_paths"] == [ref.resolve()]
    assert kwargs["mask_path"] is None
    meta = json.loads((tmp_path / "out" / "hero.json").read_text())
    assert meta["reference_paths"] == [str(ref.resolve())]
    assert any(isinstance(b, Image) for b in blocks)


def test_edit_image_missing_reference_is_a_tool_error(fake):
    with pytest.raises(ToolError, match="not found"):
        server.edit_image(prompt="x", reference_paths=["nope.png"])


def test_edit_image_accepts_inline_references_after_paths(fake, tmp_path):
    (tmp_path / "brand.png").write_bytes(png_bytes(64, 64))
    inline = png_bytes(20, 10)
    seen = []

    def edit(**kwargs):
        seen.extend((p, p.read_bytes()) for p in kwargs["reference_paths"])
        return [png_bytes(1024, 1024)]

    fake.edit = edit
    encoded = base64.b64encode(inline).decode()
    server.edit_image(
        prompt="photo",
        reference_paths=["brand.png"],
        reference_images=[encoded, "data:image/jpeg;base64," + encoded],  # wrong type is ignored
        filename="photo",
    )
    assert [p.name for p, _ in seen] == ["brand.png", "reference-1.png", "reference-2.png"]
    assert seen[1][1] == seen[2][1] == inline
    assert not seen[1][0].exists()  # temporary files are removed

    sidecar = (tmp_path / "out" / "photo.json").read_text()
    assert json.loads(sidecar)["inline_references"] == 2
    assert encoded not in sidecar


@pytest.mark.parametrize(
    "raw, message",
    [
        ("not base64!", "not valid base64"),
        ("data:image/png,abc", "not a base64-encoded"),
        (base64.b64encode(b"plain text").decode(), "not a readable"),
        ("", "not a readable"),
    ],
)
def test_edit_image_rejects_bad_inline_references(fake, raw, message):
    with pytest.raises(ToolError, match=message):
        server.edit_image(prompt="x", reference_images=[raw])
    assert fake.calls == []


def test_edit_image_limits_total_references(fake):
    encoded = base64.b64encode(png_bytes(8, 8)).decode()
    with pytest.raises(ToolError, match="between 1 and 8"):
        server.edit_image(prompt="x")
    with pytest.raises(ToolError, match="between 1 and 8"):
        server.edit_image(prompt="x", reference_paths=["a.png"], reference_images=[encoded] * 8)


@pytest.mark.parametrize("extra, side", [({}, 512), ({"preview_size": 900}, 900)])
def test_edit_image_preview_size(fake, extra, side):
    encoded = base64.b64encode(png_bytes(8, 8)).decode()
    blocks = server.edit_image(prompt="x", reference_images=[encoded], **extra)
    preview = next(b for b in blocks if isinstance(b, Image)).to_image_content()
    with PILImage.open(io.BytesIO(base64.b64decode(preview.data))) as img:
        assert max(img.size) == side


def test_api_failure_becomes_tool_error(fake):
    fake.error = ImageAPIError("OpenAI rate limit hit (HTTP 429).")
    with pytest.raises(ToolError, match="rate limit"):
        server.generate_image(prompt="x")


def test_list_generated_images_reports_prompt_and_dimensions(fake, tmp_path):
    server.generate_image(prompt="A blue bird", filename="bird")
    (tmp_path / "out" / "orphan.png").write_bytes(png_bytes(32, 16))
    text = server.list_generated_images()
    assert "2 image(s)" in text
    assert "bird.png (1024x1024" in text and "prompt: A blue bird" in text
    assert "orphan.png (32x16" in text and "no metadata sidecar" in text


def _status_error(cls, status: int, message: str, code: str | None = None):
    request = httpx.Request("POST", "https://api.openai.com/v1/images/generations")
    response = httpx.Response(status, request=request, headers={"x-request-id": "req_123"})
    body = {"error": {"message": message, "code": code, "type": "invalid_request_error"}}
    return cls(message, response=response, body=body["error"])


@pytest.mark.parametrize(
    "exc, expected",
    [
        (_status_error(openai.PermissionDeniedError, 403, "Your organization must be verified to use the model `gpt-image-2`."), "Organization Verification"),
        (_status_error(openai.BadRequestError, 400, "Your request was rejected as a result of our safety system.", "moderation_blocked"), "safety system"),
        (_status_error(openai.RateLimitError, 429, "Rate limit reached", "rate_limit_exceeded"), "rate limit"),
        (openai.APITimeoutError(httpx.Request("POST", "https://api.openai.com/v1/images/generations")), "timed out after 180s"),
    ],
)
def test_translate_error_gives_actionable_messages(exc, expected):
    text = translate_error(exc, model="gpt-image-2", timeout_seconds=180)
    assert expected in text
    if isinstance(exc, openai.APIStatusError):
        assert "req_123" in text
