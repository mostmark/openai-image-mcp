"""MCP tool definitions. Run with ``openai-image-mcp`` or ``python -m openai_image_mcp``."""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import TextContent
from pydantic import Field

from .client import ConfigError, ImageAPIError, ImageClient, Settings, load_settings
from .images import (
    MAX_PREVIEW_SIDE,
    PREVIEW_MAX_SIDE,
    SIZE_PRESETS,
    ImageRequestError,
    ResolvedSize,
    decode_inline_image,
    list_images,
    resolve_size,
    save_image,
    validate_background,
)

log = logging.getLogger("openai_image_mcp")

Quality = Literal["auto", "low", "medium", "high"]
Background = Literal["auto", "opaque", "transparent"]
OutputFormat = Literal["png", "jpeg", "webp"]

_SIZE_RULES = (
    "SIZE: pass a preset name or explicit WIDTHxHEIGHT. Presets: 'square' (1024x1024), "
    "'landscape' (1536x1024), 'portrait' (1024x1536), 'hero' (1920x1088), 'banner' (1536x512), "
    "'auto' (model picks). Explicit sizes are rounded to the nearest multiple of 16 (minimum 256); "
    "the aspect ratio must be between 1:3 and 3:1 and neither side may exceed 3840. The result text "
    "reports the size actually produced, so check it if the exact pixel size matters. "
    "BACKGROUND: 'transparent' produces an alpha channel and requires output_format 'png' or 'webp' "
    "(never 'jpeg'); use it for logos, icons and cut-out illustrations. "
    "QUALITY: 'low' is fast and cheap (good for drafts and iteration), 'high' is slow (can take over "
    "a minute) and detailed; 'auto' lets the model choose."
)

_RETURN_RULES = (
    "RETURNS: for each image, a text block with the absolute file path, final width x height, model, "
    "quality and the path of a .json sidecar holding the prompt and settings, followed by a small "
    "JPEG preview (longest side 512px) so you can inspect the result. The full-resolution file is "
    "already on disk; reference it by the returned path (for example as a site asset)."
)

mcp = MCPServer(
    "openai-image-mcp",
    instructions=(
        "Generates and edits images with OpenAI's image models and writes them into the current "
        "project's IMAGE_OUTPUT_DIR (default ./assets/generated). Use generate_image for new "
        "images from text, edit_image when existing images must guide the result (consistent "
        "style across assets, modifications, masked fills), and list_generated_images to see "
        "what earlier sessions produced."
    ),
)

_settings: Settings | None = None
_client: ImageClient | None = None


def configure(settings: Settings, client: ImageClient | None = None) -> None:
    """Install settings and (optionally) a pre-built client; used by main() and tests."""
    global _settings, _client
    _settings = settings
    _client = client or ImageClient(settings)


def _get_settings() -> Settings:
    if _settings is None:
        try:
            configure(load_settings())
        except ConfigError as exc:
            raise ToolError(str(exc)) from exc
    assert _settings is not None
    return _settings


def _get_client() -> ImageClient:
    _get_settings()
    assert _client is not None
    return _client


def _prepare(size: str, background: str, output_format: str) -> ResolvedSize:
    try:
        validate_background(background, output_format)
        return resolve_size(size)
    except ImageRequestError as exc:
        raise ToolError(str(exc)) from exc


def _resolve_input_path(raw: str, label: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.is_file():
        raise ToolError(
            f"{label} {raw!r} was not found (resolved to {path}). Paths may be absolute or "
            f"relative to the server's working directory ({Path.cwd()})."
        )
    return path.resolve()


def _build_result(
    images: list[bytes],
    *,
    prompt: str,
    resolved: ResolvedSize,
    quality: str,
    background: str,
    output_format: str,
    filename: str | None,
    extra_metadata: dict[str, object],
    preview_size: int = PREVIEW_MAX_SIDE,
) -> list[TextContent | Image]:
    settings = _get_settings()
    blocks: list[TextContent | Image] = []
    for index, data in enumerate(images):
        # With n > 1 and an explicit filename, later images get -2, -3, ... via collision handling.
        saved = save_image(
            data,
            output_dir=settings.output_dir,
            prompt=prompt,
            extension=output_format,
            filename=filename,
            metadata={
                "model": settings.model,
                "requested_size": resolved.requested,
                "api_size": resolved.final,
                "quality": quality,
                "background": background,
                "output_format": output_format,
                **extra_metadata,
            },
            preview_max_side=preview_size,
        )
        note = ""
        if resolved.was_adjusted:
            note = f" (requested {resolved.requested}, rounded to {resolved.final})"
        label = f"Image {index + 1} of {len(images)}" if len(images) > 1 else "Image"
        blocks.append(
            TextContent(
                type="text",
                text=(
                    f"{label} saved: {saved.path}\n"
                    f"Size: {saved.width}x{saved.height}{note}\n"
                    f"Model: {settings.model}, quality: {quality}, background: {background}, "
                    f"format: {output_format}\n"
                    f"Metadata: {saved.sidecar_path}"
                ),
            )
        )
        blocks.append(Image(data=saved.preview_jpeg, format="jpeg"))
    return blocks


@mcp.tool(
    description=(
        "Generate one or more brand-new images from a text prompt using OpenAI's image model, "
        "save them as files in the project's generated-assets directory, and return a small preview "
        "of each. Use this when no existing image needs to guide the result. If you need the new "
        "image to match the look of images you already have (a brand board, an earlier asset, a "
        "photo to modify), use edit_image instead and pass those files as references. "
        "Write prompts as a full description: subject, style, composition, lighting, colour palette, "
        "and any text that must appear. " + _SIZE_RULES + " " + _RETURN_RULES
    )
)
def generate_image(
    prompt: Annotated[str, Field(description="Full description of the image to create.")],
    size: Annotated[
        str,
        Field(description="Preset name (square, landscape, portrait, hero, banner, auto) or WIDTHxHEIGHT."),
    ] = "square",
    quality: Annotated[Quality, Field(description="auto, low (fast draft), medium, or high (slow, detailed).")] = "auto",
    background: Annotated[
        Background,
        Field(description="auto, opaque, or transparent (transparent requires png or webp)."),
    ] = "auto",
    output_format: Annotated[OutputFormat, Field(description="File format: png, jpeg, or webp.")] = "png",
    filename: Annotated[
        str | None,
        Field(description="Optional file name without extension. Defaults to a slug of the prompt plus a timestamp. Never overwrites: a taken name gets -2, -3, ..."),
    ] = None,
    n: Annotated[int, Field(ge=1, le=4, description="How many variations to generate (1-4).")] = 1,
) -> list[TextContent | Image]:
    resolved = _prepare(size, background, output_format)
    client = _get_client()
    try:
        images = client.generate(
            prompt=prompt,
            size=resolved.final,
            quality=quality,
            background=background,
            output_format=output_format,
            n=n,
        )
    except ImageAPIError as exc:
        raise ToolError(str(exc)) from exc
    return _build_result(
        images,
        prompt=prompt,
        resolved=resolved,
        quality=quality,
        background=background,
        output_format=output_format,
        filename=filename,
        extra_metadata={"tool": "generate_image", "n": n},
    )


@mcp.tool(
    description=(
        "Create a new image that is guided by one or more existing images (1-8 reference files) plus "
        "a text prompt, save it to the project's generated-assets directory, and return a preview. "
        "The model sees every reference image and the prompt together, so use this tool whenever the "
        "result must stay consistent with images you already have: to keep one visual style across a "
        "whole set of assets, pass the same brand-board or style-reference image in reference_paths "
        "for every asset and describe the new subject in the prompt (for example 'In the style of the "
        "reference: a hero illustration of a lighthouse at dawn'). Also use it to modify an image "
        "(change colours, add or remove elements, restyle it) or to combine several images into one. "
        "For a brand-new image with no reference, use generate_image. "
        "MASKING: mask_path is an optional PNG the same size as the first reference whose transparent "
        "pixels mark the region to change. Masking is prompt-guided rather than pixel-exact: the model "
        "treats the mask as strong guidance and may adjust areas near the edge, so always describe "
        "the desired change in the prompt too. Paths may be absolute or relative to the server's "
        "working directory. "
        "INLINE IMAGES: callers without access to the server's file system (such as a web page) can send "
        "references as base64 in reference_images instead of, or together with, reference_paths; the "
        "total is still 1-8. Prefer reference_paths whenever the files are on disk. " + _SIZE_RULES + " " + _RETURN_RULES
    )
)
def edit_image(
    prompt: Annotated[str, Field(description="What the new image should show; describe how the references should influence it.")],
    reference_paths: Annotated[
        list[str] | None,
        Field(max_length=8, description="Image files (png, jpeg, or webp) that guide the result. 1-8 references in total, counting reference_images."),
    ] = None,
    mask_path: Annotated[
        str | None,
        Field(description="Optional PNG mask for the first reference; transparent pixels mark the area to change."),
    ] = None,
    size: Annotated[
        str,
        Field(description="Preset name (square, landscape, portrait, hero, banner, auto) or WIDTHxHEIGHT."),
    ] = "square",
    quality: Annotated[Quality, Field(description="auto, low (fast draft), medium, or high (slow, detailed).")] = "auto",
    background: Annotated[
        Background,
        Field(description="auto, opaque, or transparent (transparent requires png or webp)."),
    ] = "auto",
    output_format: Annotated[OutputFormat, Field(description="File format: png, jpeg, or webp.")] = "png",
    filename: Annotated[
        str | None,
        Field(description="Optional file name without extension. Defaults to a slug of the prompt plus a timestamp. Never overwrites."),
    ] = None,
    reference_images: Annotated[
        list[str] | None,
        Field(max_length=8, description="Reference images sent inline as base64 or data: URLs (png, jpeg, or webp). Used after any reference_paths."),
    ] = None,
    preview_size: Annotated[
        int,
        Field(ge=256, le=MAX_PREVIEW_SIDE, description="Longest side in pixels of the returned JPEG preview. Raise it only when the preview itself is shown to a person."),
    ] = PREVIEW_MAX_SIDE,
) -> list[TextContent | Image]:
    resolved = _prepare(size, background, output_format)
    reference_paths = reference_paths or []
    reference_images = reference_images or []
    if not 1 <= len(reference_paths) + len(reference_images) <= 8:
        raise ToolError(
            "Pass between 1 and 8 reference images in total, in reference_paths and/or reference_images."
        )
    refs = [_resolve_input_path(p, "Reference image") for p in reference_paths]
    try:
        inline = [
            decode_inline_image(raw, f"reference_images[{i}]") for i, raw in enumerate(reference_images)
        ]
    except ImageRequestError as exc:
        raise ToolError(str(exc)) from exc
    mask = _resolve_input_path(mask_path, "Mask image") if mask_path else None
    client = _get_client()
    try:
        # Inline references only live on disk for the duration of the API call.
        with tempfile.TemporaryDirectory(prefix="openai-image-mcp-") as tmp:
            inline_paths = []
            for i, (data, extension) in enumerate(inline):
                path = Path(tmp) / f"reference-{i + 1}.{extension}"
                path.write_bytes(data)
                inline_paths.append(path)
            images = client.edit(
                prompt=prompt,
                reference_paths=refs + inline_paths,
                mask_path=mask,
                size=resolved.final,
                quality=quality,
                background=background,
                output_format=output_format,
            )
    except ImageAPIError as exc:
        raise ToolError(str(exc)) from exc
    return _build_result(
        images,
        prompt=prompt,
        resolved=resolved,
        quality=quality,
        background=background,
        output_format=output_format,
        filename=filename,
        extra_metadata={
            "tool": "edit_image",
            "reference_paths": [str(p) for p in refs],
            "inline_references": len(inline),
            "mask_path": str(mask) if mask else None,
        },
        preview_size=preview_size,
    )


@mcp.tool(
    description=(
        "List the images this server has written to the project's generated-assets directory "
        "(IMAGE_OUTPUT_DIR, default ./assets/generated): absolute path, pixel dimensions, file size in "
        "KB, and the prompt that produced each one when its .json sidecar exists. Use it at the start "
        "of a session to discover assets (such as a brand board) created earlier, so you can reuse "
        "them or pass them to edit_image as references."
    )
)
def list_generated_images() -> str:
    settings = _get_settings()
    directory = settings.output_dir.resolve()
    entries = list_images(settings.output_dir)
    if not entries:
        return f"No generated images found in {directory}."
    lines = [f"{len(entries)} image(s) in {directory}:"]
    for e in entries:
        dims = f"{e['width']}x{e['height']}" if e["width"] else "unknown size"
        prompt = f" - prompt: {e['prompt']}" if e["prompt"] else " - no metadata sidecar"
        lines.append(f"- {e['path']} ({dims}, {e['size_kb']} KB){prompt}")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"openai-image-mcp: {exc}", file=sys.stderr)
        sys.exit(1)
    configure(settings)
    log.info(
        "starting (model=%s, output_dir=%s, timeout=%ss, base_url=%s)",
        settings.model, settings.output_dir.resolve(), settings.timeout_seconds,
        settings.base_url or "default",
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
