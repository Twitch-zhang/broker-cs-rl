"""模型输出协议：每次生成要么是一条给客户的回复，要么是恰好一个工具调用。

工具调用采用 Hermes / Qwen 的原生格式，Qwen 系列不需要重新学习格式：

    <tool_call>
    {"name": "get_assets", "arguments": {}}
    </tool_call>

工具结果以 <tool_response> 包裹，放在 user 角色里回传，和 Qwen 聊天模板对
role=tool 消息的渲染结果一致。这样对话可以只用 system/user/assistant 三种
角色表示，任何聊天模板都能处理。

解析故意从严：一次只允许一个调用，调用前后不允许夹带文字。训练时宽松解析会
让模型学到“差不多就行”，上线后换一个严格的解析器就会出错。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESPONSE_OPEN = "<tool_response>"
TOOL_RESPONSE_CLOSE = "</tool_response>"
PROTOCOL_TAGS = (TOOL_CALL_OPEN, TOOL_CALL_CLOSE, TOOL_RESPONSE_OPEN, TOOL_RESPONSE_CLOSE)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*\})\s*</tool_call>", re.DOTALL)


@dataclass
class Action:
    kind: str  # "tool" | "message" | "invalid"
    name: str | None = None
    arguments: dict[str, Any] | None = None
    text: str | None = None
    error: str | None = None


def tool_action(name: str, **arguments: str) -> Action:
    return Action(kind="tool", name=name, arguments=dict(arguments))


def message_action(text: str) -> Action:
    return Action(kind="message", text=text)


def render_action(action: Action) -> str:
    if action.kind == "tool":
        payload = json.dumps({"name": action.name, "arguments": action.arguments or {}}, ensure_ascii=False)
        return f"{TOOL_CALL_OPEN}\n{payload}\n{TOOL_CALL_CLOSE}"
    if action.kind == "message":
        return action.text or ""
    raise ValueError("invalid 动作无法渲染")


def render_tool_response(result: dict[str, Any]) -> str:
    return f"{TOOL_RESPONSE_OPEN}\n{json.dumps(result, ensure_ascii=False)}\n{TOOL_RESPONSE_CLOSE}"


def is_tool_response(content: str) -> bool:
    return content.startswith(TOOL_RESPONSE_OPEN)


def parse_action(raw: str) -> Action:
    text = raw.strip()
    if not text:
        return Action(kind="invalid", error="空输出")
    if TOOL_CALL_OPEN in text or TOOL_CALL_CLOSE in text:
        match = _TOOL_CALL_RE.fullmatch(text)
        if match is None:
            return Action(kind="invalid", error="工具调用必须独占整条输出，且只能有一个")
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            return Action(kind="invalid", error=f"工具调用不是合法 JSON: {exc.msg}")
        if not isinstance(payload, dict) or set(payload) != {"name", "arguments"}:
            return Action(kind="invalid", error="工具调用必须恰好包含 name 和 arguments 两个字段")
        if not isinstance(payload["name"], str) or not isinstance(payload["arguments"], dict):
            return Action(kind="invalid", error="name 必须是字符串，arguments 必须是对象")
        return Action(kind="tool", name=payload["name"], arguments=payload["arguments"])
    if any(tag in text for tag in PROTOCOL_TAGS) or "<|im_" in text:
        return Action(kind="invalid", error="回复中出现了协议标签")
    return Action(kind="message", text=text)
