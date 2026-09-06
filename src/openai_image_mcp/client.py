"""Configuration and the thin wrapper around the OpenAI Images API."""

from __future__ import annotations

import base64
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openai
from openai import OpenAI

log = logging.getLogger("openai_image_mcp")

DEFAULT_MODEL = "gpt-image-2"
DEFAULT_OUTPUT_DIR = "./assets/generated"
DEFAULT_TIMEOUT_SECONDS = 180.0


class ConfigError(RuntimeError):
    """Raised at startup when the environment is unusable."""


class ImageAPIError(RuntimeError):
    """An OpenAI failure translated into a short, actionable message."""


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str | None = None
    model: str = DEFAULT_MODEL
    output_dir: Path = field(default_factory=lambda: Path(DEFAULT_OUTPUT_DIR))
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


def load_settings(env: dict[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    api_key = (env.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise ConfigError(
            "OPENAI_API_KEY is not set. Export it or pass it with "
            "`claude mcp add ... -e OPENAI_API_KEY=sk-...`."
        )
    timeout_raw = env.get("IMAGE_TIMEOUT_SECONDS", "").strip()
    try:
        timeout = float(timeout_raw) if timeout_raw else DEFAULT_TIMEOUT_SECONDS
    except ValueError as exc:
        raise ConfigError(f"IMAGE_TIMEOUT_SECONDS must be a number, got {timeout_raw!r}.") from exc
    if timeout <= 0:
        raise ConfigError("IMAGE_TIMEOUT_SECONDS must be positive.")
    return Settings(
        api_key=api_key,
        base_url=(env.get("OPENAI_BASE_URL") or "").strip() or None,
        model=(env.get("OPENAI_IMAGE_MODEL") or "").strip() or DEFAULT_MODEL,
        output_dir=Path((env.get("IMAGE_OUTPUT_DIR") or "").strip() or DEFAULT_OUTPUT_DIR),
        timeout_seconds=timeout,
    )


def build_openai_client(settings: Settings) -> OpenAI:
    # max_retries is left at the SDK default so transient errors are retried by the SDK.
    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout=settings.timeout_seconds,
    )


def _request_id(exc: BaseException) -> str:
    rid = getattr(exc, "request_id", None)
    return f" (request id: {rid})" if rid else ""


def _error_text(exc: openai.APIError) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict) and inner.get("message"):
            return str(inner["message"])
    return getattr(exc, "message", None) or str(exc)


def translate_error(exc: BaseException, *, model: str, timeout_seconds: float) -> str:
    """Map OpenAI SDK exceptions to short messages a calling model can act on."""
    if isinstance(exc, openai.APITimeoutError):
        return (
            f"The request timed out after {timeout_seconds:.0f}s. High-quality generations can take "
            f"over a minute; retry with quality='low' or 'medium', or raise IMAGE_TIMEOUT_SECONDS."
            f"{_request_id(exc)}"
        )
    if isinstance(exc, openai.APIConnectionError):
        return (
            "Could not reach the OpenAI API. Check the network and OPENAI_BASE_URL "
            f"if one is configured. Details: {exc}"
        )
    if isinstance(exc, openai.APIStatusError):
        code = (getattr(exc, "code", None) or "").lower()
        text = _error_text(exc)
        lowered = text.lower()
        rid = _request_id(exc)

        if isinstance(exc, openai.AuthenticationError):
            return f"OpenAI rejected the API key (HTTP 401). Check OPENAI_API_KEY.{rid}"
        if "verif" in lowered or (isinstance(exc, openai.PermissionDeniedError) and "organization" in lowered):
            return (
                f"Your OpenAI organization is not verified for {model}. Complete API Organization "
                "Verification at https://platform.openai.com/settings/organization/general, wait a few "
                f"minutes, then retry.{rid} Details: {text}"
            )
        if isinstance(exc, openai.PermissionDeniedError):
            return f"Permission denied by OpenAI (HTTP 403).{rid} Details: {text}"
        if code in ("moderation_blocked", "content_policy_violation") or "safety system" in lowered:
            return (
                "OpenAI's safety system rejected this prompt or reference image. Rephrase the prompt "
                f"(avoid real people, violence, or protected content) and try again.{rid} Details: {text}"
            )
        if isinstance(exc, openai.RateLimitError):
            if "quota" in lowered or code == "insufficient_quota":
                return f"OpenAI reports the account is out of quota or credit (HTTP 429).{rid} Details: {text}"
            return (
                "OpenAI rate limit hit (HTTP 429). Wait a moment and retry, or lower n. "
                f"{rid} Details: {text}"
            )
        if isinstance(exc, openai.NotFoundError):
            return f"Model {model!r} was not found. Check OPENAI_IMAGE_MODEL.{rid} Details: {text}"
        if isinstance(exc, openai.BadRequestError):
            return f"OpenAI rejected the request (HTTP 400).{rid} Details: {text}"
        return f"OpenAI API error (HTTP {exc.status_code}).{rid} Details: {text}"
    return f"Unexpected error while calling the OpenAI API: {exc}"


def _decode_images(response: Any) -> list[bytes]:
    data = getattr(response, "data", None) or []
    images: list[bytes] = []
    for item in data:
        b64 = getattr(item, "b64_json", None)
        if not b64:
            raise ImageAPIError(
                "The API returned an image without inline data (b64_json). This server needs the "
                "gpt-image family or a gateway that returns base64 image data."
            )
        images.append(base64.b64decode(b64))
    if not images:
        raise ImageAPIError("The API returned no images.")
    return images


class ImageClient:
    """Generation and edit calls, returning raw image bytes."""

    def __init__(self, settings: Settings, client: OpenAI | None = None):
        self.settings = settings
        self._client = client or build_openai_client(settings)

    @property
    def model(self) -> str:
        return self.settings.model

    def _call(self, fn: Any, **kwargs: Any) -> list[bytes]:
        try:
            response = fn(**kwargs)
        except openai.OpenAIError as exc:
            message = translate_error(
                exc, model=self.model, timeout_seconds=self.settings.timeout_seconds
            )
            log.info("OpenAI call failed: %s", message)
            raise ImageAPIError(message) from exc
        return _decode_images(response)

    def generate(
        self,
        *,
        prompt: str,
        size: str,
        quality: str,
        background: str,
        output_format: str,
        n: int = 1,
    ) -> list[bytes]:
        log.info("generate: model=%s size=%s quality=%s n=%d", self.model, size, quality, n)
        return self._call(
            self._client.images.generate,
            model=self.model,
            prompt=prompt,
            size=size,
            quality=quality,
            background=background,
            output_format=output_format,
            n=n,
        )

    def edit(
        self,
        *,
        prompt: str,
        reference_paths: list[Path],
        mask_path: Path | None,
        size: str,
        quality: str,
        background: str,
        output_format: str,
    ) -> list[bytes]:
        log.info(
            "edit: model=%s size=%s quality=%s refs=%d mask=%s",
            self.model, size, quality, len(reference_paths), bool(mask_path),
        )
        handles = [p.open("rb") for p in reference_paths]
        mask = mask_path.open("rb") if mask_path else None
        try:
            kwargs: dict[str, Any] = dict(
                model=self.model,
                prompt=prompt,
                image=handles if len(handles) > 1 else handles[0],
                size=size,
                quality=quality,
                background=background,
                output_format=output_format,
            )
            if mask is not None:
                kwargs["mask"] = mask
            return self._call(self._client.images.edit, **kwargs)
        finally:
            for h in handles:
                h.close()
            if mask is not None:
                mask.close()
