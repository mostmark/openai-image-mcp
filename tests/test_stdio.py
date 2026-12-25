"""Start the server over stdio and confirm list_tools exposes the three tools."""

from __future__ import annotations

import asyncio
import os
import sys

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

EXPECTED = {"generate_image", "edit_image", "list_generated_images"}


def test_list_tools_over_stdio(tmp_path):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "openai_image_mcp"],
        env={**os.environ, "OPENAI_API_KEY": "test-key-no-network", "IMAGE_OUTPUT_DIR": str(tmp_path)},
        cwd=tmp_path,
    )

    async def run():
        async with Client(params) as client:
            result = await client.list_tools()
            return {t.name: t for t in result.tools}

    tools = asyncio.run(run())
    assert set(tools) == EXPECTED
    for tool in tools.values():
        assert tool.description and len(tool.description) > 80
        assert tool.input_schema["type"] == "object"
    gen = tools["generate_image"].input_schema
    assert set(gen["properties"]) == {"prompt", "size", "quality", "background", "output_format", "filename", "n"}
    assert gen["required"] == ["prompt"]
    edit = tools["edit_image"].input_schema
    assert edit["required"] == ["prompt"]
    assert {"reference_paths", "reference_images", "preview_size"} <= set(edit["properties"])
