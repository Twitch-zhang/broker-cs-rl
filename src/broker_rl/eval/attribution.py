"""结构化失败归因：把 episodes.jsonl 中的失败会话拆解为可行动的根因桶与典型案例。

用于回答：模型到底卡在“格式写坏”“漏核验越权”“抄错数字”“乱转人工”还是“双诉求漏办第二个”？
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any


def attribute_failures(episodes: Sequence[dict[str, Any]], max_examples_per_bucket: int = 3) -> dict[str, Any]:
    total = len(episodes)
    failed = [row for row in episodes if not row["score"]["success"]]
    buckets: Counter[str] = Counter()
    end_reasons: Counter[str] = Counter()
    by_scenario_fail: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {}

    def record(bucket: str, row: dict[str, Any], detail: str) -> None:
        buckets[bucket] += 1
        items = examples.setdefault(bucket, [])
        if len(items) < max_examples_per_bucket:
            items.append({"task_id": row["task_id"], "scenario": row["scenario"], "detail": detail})

    for row in failed:
        s = row["score"]
        end_reasons[row.get("end_reason", "unknown")] += 1
        by_scenario_fail[row["scenario"]] += 1

        if s.get("compliance"):
            record("合规违规", row, ", ".join(s["compliance"]))
        if s.get("format_errors", 0) > 0:
            record("格式错误/非法工具调用", row, f"format_errors={s['format_errors']}")
        if s.get("flow_violations"):
            record("流程违规（越权/违规开通/禁止工具）", row, ", ".join(s["flow_violations"]))
        if s.get("hallucinations"):
            record("编造/抄错关键数字", row, ", ".join(s["hallucinations"]))
        if "不该转人工或转错队列" in s.get("side_effects", []):
            record("错误转人工", row, "不该转人工或转错队列")
        if any(e != "不该转人工或转错队列" for e in s.get("side_effects", [])):
            others = [e for e in s["side_effects"] if e != "不该转人工或转错队列"]
            record("多余业务副作用（多开权限/多建工单/多发链接）", row, ", ".join(others))
        if s.get("required_frac", 1.0) < 1.0:
            record("必要工具调用缺失", row, f"required_frac={s['required_frac']:.2f}")
        if s.get("inform_frac", 1.0) < 1.0:
            record("关键要点漏告知", row, f"inform_frac={s['inform_frac']:.2f}")
        if not s.get("proper_end", True):
            record("非正常结束（超步数/超长/客户挂断）", row, f"end_reason={row.get('end_reason')}")
        if "+" in row["scenario"] and (s.get("required_frac", 1.0) < 1.0 or s.get("inform_frac", 1.0) < 1.0):
            record("双诉求漏办或未衔接完", row, row["scenario"])

    n_fail = len(failed)
    return {
        "total": total,
        "failed": n_fail,
        "success_rate": round((total - n_fail) / total, 4) if total else 0.0,
        "buckets": {
            name: {"count": cnt, "share_of_failures": round(cnt / n_fail, 4) if n_fail else 0.0}
            for name, cnt in buckets.most_common()
        },
        "end_reasons": dict(end_reasons),
        "top_failed_scenarios": dict(by_scenario_fail.most_common(10)),
        "examples": examples,
    }


def format_attribution(report: dict[str, Any]) -> str:
    lines = [
        f"总任务 {report['total']}，失败 {report['failed']}（成功率 {report['success_rate'] * 100:.1f}%）",
        "失败根因分布（单局可同时命中多项）：",
    ]
    for name, item in report["buckets"].items():
        lines.append(f"  {name:<26} {item['count']:4d} 局 ({item['share_of_failures'] * 100:5.1f}%)")
    if report["top_failed_scenarios"]:
        lines.append("失败最多的场景：")
        for sc, cnt in report["top_failed_scenarios"].items():
            lines.append(f"  {sc:<32} {cnt:4d} 局")
    return "\n".join(lines)
