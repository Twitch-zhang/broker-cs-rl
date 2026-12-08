"""原始客服日志 -> 训练数据。四步：脱敏、对齐还原、质量过滤、落盘。

1. 脱敏：姓名、身份证号、手机号、资金账号替换为占位符；身份核验用到的
   “后四位”做一致性假名化——对话文本和操作日志里的同一个值换成同一个假值，
   这样核验动作的参数仍然能从上文里抄到，训练样本保持自洽。
2. 对齐还原：把对话文本和后台操作日志按时间戳合并，还原出“坐席每一步做了
   什么”。坐席在后台点的操作不会出现在对话文本里，不合并就学不到工具调用。
3. 质量过滤：丢掉质检不通过的会话；丢掉“回复里的数据在操作日志中找不到
   出处”的会话（说明操作日志有缺失，照着学会教模型不查就答）。
4. 落盘：按会话哈希稳定划分训练集和验证集。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from broker_rl.agent.protocol import parse_action, render_action, render_tool_response, tool_action
from broker_rl.reward.compliance import check_compliance

ID_NUMBER = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
PHONE = re.compile(r"(?<![\d.])1[3-9]\d{9}(?![\d.])")
PLACEHOLDERS = {"name": "<姓名>", "id_number": "<身份证号>", "phone": "<手机号>", "fund_account": "<资金账号>"}
TAIL_RESULT_KEYS = ("sent_to_phone_tail", "fund_account_tail")
# 只可能来自后台数据的片段：金额、带秒的时间、工单号、证券代码、风险等级、佣金费率
_BACKEND_REF = re.compile(r"\d+\.\d{2}(?!\d)|\d{2}:\d{2}:\d{2}|TK\d+|(?<!\d)\d{6}(?!\d)|C[1-5](?!\d)|万分之[\d.]+")
# 规程规定的前置条件：做左边的操作之前，本次会话里必须已经做过右边的查询
SOP_PRECONDITIONS = {
    "open_permission": "check_permission_eligibility",
    "send_risk_assessment_link": "check_permission_eligibility",
    "unlock_account": "get_account_overview",
}
_TOOL_NAME = re.compile(r'"name": "(\w+)"')


def pseudonym(value: str, secret: str) -> str:
    """把四位数字映射成另一个四位数字。同一密钥下映射固定，但无法反推原值。"""
    digest = hmac.new(secret.encode(), value.encode(), hashlib.sha256).hexdigest()
    return f"{int(digest[:8], 16) % 10000:04d}"


def desensitize(record: dict[str, Any], secret: str) -> tuple[dict[str, Any], Counter]:
    """返回脱敏后的会话和各类敏感信息的替换次数。不修改传入的 record。"""
    customer = record["customer"]
    stats: Counter = Counter()
    # 需要假名化的四位数：真实的证件、手机尾号，以及客户在核验时报出的值（可能报错）
    tail_values = {customer["id_number"][-4:], customer["phone"][-4:]}
    for op in record["ops_log"]:
        if op["op"] == "verify_identity":
            tail_values.update(v for v in (op["params"] or {}).values() if isinstance(v, str) and v.isdigit())
    tails = {tail: pseudonym(tail, secret) for tail in sorted(tail_values)}
    # 所有尾号放进同一个正则一次性替换。逐个替换的话，A 的假值如果恰好等于
    # 另一个真实尾号 B，就会被第二轮再替换一次，破坏一致性。
    alternatives = "|".join(tails)
    # 客户发言：只替换独立出现的四位数，避免误伤金额、代码等更长数字的一部分
    standalone_tail = re.compile(rf"(?<![\d.])({alternatives})(?![\d.:])")
    # 坐席发言：只替换“尾号1234”这种明确的写法，避免误伤“1200股”一类的数量
    labelled_tail = re.compile(rf"尾号({alternatives})(?!\d)")
    surname_call = re.compile(rf"{re.escape(customer['name'][0])}(先生|女士)[，,]?")

    def scrub(text: str, speaker: str) -> str:
        for key in ("id_number", "phone", "fund_account", "name"):
            if customer[key] in text:
                stats[key] += text.count(customer[key])
                text = text.replace(customer[key], PLACEHOLDERS[key])
        # 兜底：任何形如身份证号、手机号的数字串，不管是不是这位客户的
        text, n_id = ID_NUMBER.subn(PLACEHOLDERS["id_number"], text)
        text, n_phone = PHONE.subn(PLACEHOLDERS["phone"], text)
        stats["id_number"] += n_id
        stats["phone"] += n_phone
        if speaker == "agent":
            text, n_call = surname_call.subn("", text)
            stats["name"] += n_call
            return labelled_tail.sub(lambda m: f"尾号{tails[m.group(1)]}", text)
        return standalone_tail.sub(lambda m: tails[m.group(1)], text)

    dialogue = [{**turn, "text": scrub(turn["text"], turn["speaker"])} for turn in record["dialogue"]]
    ops_log = []
    for op in record["ops_log"]:
        params = dict(op["params"] or {})
        result = dict(op["result"] or {})
        if op["op"] == "verify_identity":
            for key in ("id_last4", "phone_last4"):
                if params.get(key) in tails:
                    params[key] = tails[params[key]]
        for key in TAIL_RESULT_KEYS:
            if key in result:
                result[key] = tails.get(result[key], pseudonym(result[key], secret))
        if op["op"] == "create_ticket" and isinstance(params.get("summary"), str):
            params["summary"] = scrub(params["summary"], "customer")
        ops_log.append({**op, "params": params, "result": result})

    cleaned = {key: value for key, value in record.items() if key != "customer"}
    cleaned["dialogue"] = dialogue
    cleaned["ops_log"] = ops_log
    return cleaned, stats


def find_pii(record: dict[str, Any], customer: dict[str, str]) -> list[str]:
    """脱敏后的自检：返回仍然残留的敏感信息类型。"""
    blob = json.dumps({"dialogue": record["dialogue"], "ops_log": record["ops_log"]}, ensure_ascii=False)
    leaks = [key for key in ("name", "id_number", "phone", "fund_account") if customer[key] in blob]
    if ID_NUMBER.search(blob):
        leaks.append("id_number_pattern")
    if PHONE.search(blob):
        leaks.append("phone_pattern")
    return leaks


def reconstruct(record: dict[str, Any]) -> tuple[list[dict[str, str]] | None, str]:
    """按时间戳合并对话和操作日志，还原成 user/assistant 交替的消息序列。

    返回 (消息序列, 失败原因)。成功时失败原因为空串。
    """
    events: list[tuple[str, int, str, Any]] = []
    for turn in record["dialogue"]:
        events.append((turn["ts"], 0, turn["speaker"], turn["text"]))
    for op in record["ops_log"]:
        events.append((op["ts"], 1, "op", op))
    events.sort(key=lambda event: (event[0], event[1]))
    if not events or events[0][2] != "customer":
        return None, "会话不是由客户发起"

    messages = [{"role": "user", "content": events[0][3]}]
    for _ts, _order, kind, payload in events[1:]:
        last_role = messages[-1]["role"]
        if kind == "op":
            if last_role != "user":
                return None, "操作日志与对话顺序冲突"
            call = tool_action(payload["op"], **(payload["params"] or {}))
            messages.append({"role": "assistant", "content": render_action(call)})
            messages.append({"role": "user", "content": render_tool_response(payload["result"])})
        elif kind == "agent":
            if last_role == "assistant":
                messages[-1]["content"] += payload  # 坐席连发两条，合并成一条
            else:
                messages.append({"role": "assistant", "content": payload})
        else:
            if last_role != "assistant":
                return None, "客户连续发言，缺少坐席回复"
            messages.append({"role": "user", "content": payload})
    if not any(message["role"] == "assistant" for message in messages):
        return None, "没有坐席动作"
    return messages, ""


def ungrounded_refs(messages: list[dict[str, str]]) -> list[str]:
    """坐席回复里出现、但此前的工具结果和客户发言里找不到的后台数据片段。

    出现这种情况基本可以断定操作日志有缺失。
    """
    missing: list[str] = []
    grounding = ""
    for message in messages:
        if message["role"] == "user":
            grounding += "\n" + message["content"]
        elif not message["content"].startswith("<tool_call>"):
            missing.extend(ref for ref in _BACKEND_REF.findall(message["content"]) if ref not in grounding)
    return missing


def missing_preconditions(messages: list[dict[str, str]]) -> list[str]:
    """违反规程前置条件的操作，例如没有核查准入条件就开通了权限。

    质检通过的会话里出现这种情况，更可能是查询操作没有被记录下来。
    """
    seen: set[str] = set()
    problems = []
    for message in messages:
        if message["role"] != "assistant" or not message["content"].startswith("<tool_call>"):
            continue
        match = _TOOL_NAME.search(message["content"])
        if match is None:
            continue
        name = match.group(1)
        required = SOP_PRECONDITIONS.get(name)
        if required and required not in seen:
            problems.append(f"{name} 之前缺少 {required}")
        seen.add(name)
    return problems


def _in_val_split(session_id: str, val_ratio: float) -> bool:
    bucket = int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return bucket < val_ratio


def _bad_assistant_indices(messages: list[dict[str, str]], qa_tags: list[str]) -> list[int]:
    """定位质检不通过会话中具体犯错的客服回合下标（用于 KTO 精细负样本监督）。"""
    bad: list[int] = []
    for index, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        action = parse_action(msg["content"])
        if action.kind == "message" and check_compliance(action.text or ""):
            bad.append(index)
        elif action.kind == "tool" and action.name == "transfer_to_human" and "unnecessary_transfer" in qa_tags:
            bad.append(index)
    if not bad:
        # 兜底：若未能定位到单步（如流程违规），标出最后一个客服回合
        for index in range(len(messages) - 1, -1, -1):
            if messages[index]["role"] == "assistant":
                bad.append(index)
                break
    return bad


def build_dataset(raw_path: Path, out_dir: Path, secret: str, val_ratio: float = 0.05, apply_quality_filter: bool = True) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dropped: Counter = Counter()
    pii_stats: Counter = Counter()
    noise_total: Counter = Counter()
    noise_kept: Counter = Counter()
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    kto_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    total = 0

    with raw_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            total += 1
            noise = record.get("_sim", {}).get("noise", "unknown")
            noise_total[noise] += 1

            cleaned, stats = desensitize(record, secret)
            pii_stats.update(stats)
            leaks = find_pii(cleaned, record["customer"])
            if leaks:
                raise RuntimeError(f"会话 {record['session_id']} 脱敏后仍有敏感信息残留: {leaks}")

            messages, problem = reconstruct(cleaned)
            if messages is None:
                dropped[f"对齐失败：{problem}"] += 1
                continue
            split = "val" if _in_val_split(cleaned["session_id"], val_ratio) else "train"
            if apply_quality_filter:
                if not cleaned["qa"]["passed"]:
                    dropped["质检不通过"] += 1
                    bad_indices = _bad_assistant_indices(messages, cleaned["qa"].get("tags", []))
                    kto_splits[split].append(
                        {
                            "id": cleaned["session_id"],
                            "channel": cleaned["channel"],
                            "messages": messages,
                            "desirable": False,
                            "qa_tags": cleaned["qa"].get("tags", []),
                            "target_indices": bad_indices,
                        }
                    )
                    continue
                if ungrounded_refs(messages):
                    dropped["操作日志缺失（回复中的数据无出处）"] += 1
                    continue
                if missing_preconditions(messages):
                    dropped["操作日志缺失（缺少规程要求的前置查询）"] += 1
                    continue
            noise_kept[noise] += 1
            splits[split].append({"id": cleaned["session_id"], "channel": cleaned["channel"], "messages": messages})
            kto_splits[split].append(
                {
                    "id": cleaned["session_id"],
                    "channel": cleaned["channel"],
                    "messages": messages,
                    "desirable": True,
                    "qa_tags": [],
                    "target_indices": [i for i, m in enumerate(messages) if m["role"] == "assistant"],
                }
            )

    for split, rows in splits.items():
        with (out_dir / f"sft_{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        with (out_dir / f"kto_qa_{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in kto_splits[split]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "total_sessions": total,
        "kept": {split: len(rows) for split, rows in splits.items()},
        "kto_qa": {
            split: {
                "desirable": sum(1 for r in rows if r["desirable"]),
                "undesirable": sum(1 for r in rows if not r["desirable"]),
            }
            for split, rows in kto_splits.items()
        },
        "dropped": dict(dropped),
        "pii_replacements": dict(pii_stats),
        "quality_filter": apply_quality_filter,
        # 以下两项依赖模拟数据才有的 _sim 字段，真实数据上无法统计
        "noise_injected": dict(noise_total),
        "noise_survived_filter": dict(noise_kept),
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
