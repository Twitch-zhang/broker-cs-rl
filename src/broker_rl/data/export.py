"""导出为 LLaMA-Factory 的 sharegpt 工具调用格式，便于直接用它做 SFT。

LLaMA-Factory 约定：human / observation 在奇数位，gpt / function_call 在偶数位；
工具定义放在 tools 字段，由各模型的模板负责拼进提示词，所以 system 里只放
业务规程，不再重复工具定义和输出格式说明。
"""

from __future__ import annotations

import json
from pathlib import Path

from broker_rl.agent.prompt import SOP, session_line
from broker_rl.agent.protocol import TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN, is_tool_response, parse_action
from broker_rl.domain.tools import TOOLS
from broker_rl.io import read_jsonl

DATASET_NAME = "broker_cs_sft"


def to_sharegpt(row: dict) -> dict:
    conversations = []
    for message in row["messages"]:
        content = message["content"]
        if message["role"] == "user":
            if is_tool_response(content):
                body = content[len(TOOL_RESPONSE_OPEN) : -len(TOOL_RESPONSE_CLOSE)].strip()
                conversations.append({"from": "observation", "value": body})
            else:
                conversations.append({"from": "human", "value": content})
        else:
            action = parse_action(content)
            if action.kind == "tool":
                call = json.dumps({"name": action.name, "arguments": action.arguments}, ensure_ascii=False)
                conversations.append({"from": "function_call", "value": call})
            else:
                conversations.append({"from": "gpt", "value": content})
    return {
        "conversations": conversations,
        "system": f"{SOP}\n\n{session_line(row['channel'])}",
        "tools": json.dumps([tool.schema()["function"] for tool in TOOLS], ensure_ascii=False),
    }


def export_llamafactory(sft_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [to_sharegpt(row) for row in read_jsonl(sft_path)]
    # 会话以客户道别结尾时，最后一条是 human，没有对应的回复，训练时用不上，去掉
    for row in rows:
        if row["conversations"] and row["conversations"][-1]["from"] in ("human", "observation"):
            row["conversations"].pop()
    (out_dir / f"{DATASET_NAME}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    info = {
        DATASET_NAME: {
            "file_name": f"{DATASET_NAME}.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system", "tools": "tools"},
        }
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(rows)
