"""Template for a user-defined LLM-callable tool.

File location: ~/.mlx/tools/<name>.py
Loaded automatically by `mlx_mtp.fn_tools`.

Required: a module-level `TOOL = Tool(...)` whose handler takes kwargs
matching the JSONSchema `properties` and returns a JSON-serializable dict.
"""

from mlx_mtp.fn_tools import Tool


def _handler(arg1: str, arg2: int = 0) -> dict:
    """The tool's actual work. Return a JSON-serializable dict."""
    return {"ok": True, "echo": arg1, "n": arg2}


TOOL = Tool(
    name="__TOOL_NAME__",
    description="One-line description shown to the model in the tools array.",
    parameters={
        "type": "object",
        "properties": {
            "arg1": {
                "type": "string",
                "description": "What arg1 means.",
            },
            "arg2": {
                "type": "integer",
                "description": "What arg2 means.",
                "default": 0,
            },
        },
        "required": ["arg1"],
    },
    handler=_handler,
)
