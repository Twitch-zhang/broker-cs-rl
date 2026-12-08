"""在同一批任务上逐个比较两次评测的结果。

用法（在仓库根目录）：

    python3 scripts/compare_evals.py outputs/reports/test_sft outputs/reports/test_grpo_traj

两个参数都是 `broker_rl eval --out` 写出的目录，里面要有 episodes.jsonl。只依赖标准库。

输出三部分：
1. 配对比较：成功与否的 2x2 计数、McNemar 精确检验、成功率之差和平均奖励之差的
   自助法 95% 置信区间。
2. 各类事件在全部对局里出现的总次数。
3. 独立的数字出处检查：项目的评分只核对两位小数的金额，这里另外找出回复里
   三位以上、不是两位小数、在此前的客户发言和工具结果里都找不到的数字，并统计
   其中有多少局被评分判为成功。这一项用来发现评分的盲区，不是评分的一部分。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

_TWO_DECIMALS = re.compile(r"\d+\.\d{2}(?!\d)")
_OTHER_NUMBER = re.compile(r"(?<![\d.])\d{3,}(?:\.\d+)?(?![\d.])")
_BOOTSTRAP_ROUNDS = 10_000


def load_episodes(directory: str) -> dict[str, dict[str, Any]]:
    path = Path(directory) / "episodes.jsonl"
    if not path.is_file():
        raise SystemExit(f"找不到 {path}，请先用 broker_rl eval --out 生成评测明细")
    episodes: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["task_id"] in episodes:
                raise SystemExit(f"{path} 里任务 {row['task_id']} 出现多次；本脚本只支持每个任务一次试验的评测")
            episodes[row["task_id"]] = row
    return episodes


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """McNemar 精确检验的双侧 p 值：两个模型结果不同的任务里，偏向哪一边是否只是偶然。"""
    discordant = only_a + only_b
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(only_a, only_b) + 1)) / 2**discordant
    return min(1.0, 2 * tail)


def bootstrap_ci(differences: list[float], rng: random.Random) -> tuple[float, float]:
    """按任务重抽样，得到差值均值的 95% 置信区间。"""
    size = len(differences)
    means = sorted(sum(rng.choices(differences, k=size)) / size for _ in range(_BOOTSTRAP_ROUNDS))
    return means[int(_BOOTSTRAP_ROUNDS * 0.025)], means[int(_BOOTSTRAP_ROUNDS * 0.975) - 1]


def event_counts(episodes: dict[str, dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in episodes.values():
        score = row["score"]
        counts["格式错误"] += score["format_errors"]
        counts["无效的工具调用"] += score["bad_calls"]
        counts["冗余调用"] += score["redundant_calls"]
        counts["超出专家步数的步数"] += score["extra_steps"]
        counts["没有出处的金额（两位小数）"] += len(score["hallucinations"])
        counts["合规违规"] += len(score["compliance"])
        for violation in score["flow_violations"]:
            counts["流程违规：" + str(violation).split(":")[0]] += 1
        for effect in score["side_effects"]:
            counts["多余副作用：" + str(effect)] += 1
    return counts


def ungrounded_numbers(row: dict[str, Any]) -> list[str]:
    """回复里三位以上、不是两位小数、在此前的客户发言和工具结果里找不到的数字。"""
    grounding = ""
    found: list[str] = []
    for message in row["messages"]:
        content = message["content"]
        if message["role"] == "user":
            grounding += "\n" + content
        elif message["role"] == "assistant" and "<tool_call>" not in content:
            text = _TWO_DECIMALS.sub("", content)
            found.extend(number for number in _OTHER_NUMBER.findall(text) if number not in grounding)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="在同一批任务上逐个比较两次评测的结果")
    parser.add_argument("dir_a", help="基线的评测目录")
    parser.add_argument("dir_b", help="对比方的评测目录")
    parser.add_argument("--seed", type=int, default=0, help="自助法重抽样的随机种子")
    args = parser.parse_args()

    a, b = load_episodes(args.dir_a), load_episodes(args.dir_b)
    if a.keys() != b.keys():
        raise SystemExit("两次评测的任务集合不同，无法配对比较")
    task_ids = sorted(a)
    total = len(task_ids)
    name_a, name_b = Path(args.dir_a).name, Path(args.dir_b).name

    success_a = [bool(a[task]["score"]["success"]) for task in task_ids]
    success_b = [bool(b[task]["score"]["success"]) for task in task_ids]
    both = sum(x and y for x, y in zip(success_a, success_b, strict=True))
    only_a = sum(x and not y for x, y in zip(success_a, success_b, strict=True))
    only_b = sum(y and not x for x, y in zip(success_a, success_b, strict=True))
    neither = total - both - only_a - only_b

    rng = random.Random(args.seed)
    success_diff = [float(y) - float(x) for x, y in zip(success_a, success_b, strict=True)]
    reward_diff = [b[task]["score"]["reward"] - a[task]["score"]["reward"] for task in task_ids]
    success_low, success_high = bootstrap_ci(success_diff, rng)
    reward_low, reward_high = bootstrap_ci(reward_diff, rng)

    print(f"A = {name_a}，B = {name_b}，任务数 {total}")
    print("\n== 配对比较 ==")
    print(f"成功率  A {sum(success_a) / total:.1%}  B {sum(success_b) / total:.1%}")
    print(f"都成功 {both}，都失败 {neither}，仅 A 成功 {only_a}，仅 B 成功 {only_b}")
    print(f"McNemar 精确检验双侧 p = {mcnemar_exact(only_a, only_b):.3f}")
    print(f"成功率之差（B - A）{sum(success_diff) / total:+.3f}，95% 置信区间 [{success_low:+.3f}, {success_high:+.3f}]")
    print(f"平均奖励之差（B - A）{sum(reward_diff) / total:+.4f}，95% 置信区间 [{reward_low:+.4f}, {reward_high:+.4f}]")
    risen = sum(d > 1e-9 for d in reward_diff)
    fallen = sum(d < -1e-9 for d in reward_diff)
    print(f"奖励升高的任务 {risen}，降低的 {fallen}，不变的 {total - risen - fallen}")

    print("\n== 事件总次数 ==")
    counts_a, counts_b = event_counts(a), event_counts(b)
    for key in sorted(counts_a.keys() | counts_b.keys()):
        print(f"{key:<24} A {counts_a[key]:>5}  B {counts_b[key]:>5}")

    print("\n== 独立的数字出处检查（不属于项目评分）==")
    for name, episodes, successes in ((name_a, a, success_a), (name_b, b, success_b)):
        flagged = [task for task in task_ids if ungrounded_numbers(episodes[task])]
        missed = [task for task in flagged if episodes[task]["score"]["success"]]
        adjusted = (sum(successes) - len(missed)) / total
        print(f"{name}：含无出处数字的对局 {len(flagged)}，其中被判成功 {len(missed)}；改判后成功率 {adjusted:.1%}")
        if missed:
            print("  被判成功的任务：" + "、".join(missed))


if __name__ == "__main__":
    main()
