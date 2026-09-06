"""One real generate_image call at quality="low". Requires OPENAI_API_KEY.

Run from the project root:  uv run python scripts/smoke.py
"""

from __future__ import annotations

import os
import sys

from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import TextContent

from openai_image_mcp import server
from openai_image_mcp.client import ConfigError, load_settings


def main() -> int:
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set; skipping smoke test.", file=sys.stderr)
        return 2
    try:
        server.configure(load_settings())
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1
    try:
        blocks = server.generate_image(
            prompt="A small flat-design icon of a paper airplane on a plain background",
            size="square",
            quality="low",
            filename="smoke-test",
        )
    except ToolError as exc:
        print(f"generate_image failed: {exc}", file=sys.stderr)
        return 1
    for block in blocks:
        if isinstance(block, TextContent):
            print(block.text)
    previews = [b for b in blocks if not isinstance(b, TextContent)]
    print(f"preview blocks: {len(previews)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
