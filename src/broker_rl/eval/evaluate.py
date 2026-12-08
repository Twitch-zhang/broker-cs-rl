"""评测：在一批任务上跑策略，汇报与奖励权重无关的业务指标。

核心指标：
- 任务成功率：业务状态办对、要点说全、正常结束、零违规，四项同时满足。
- pass^k：同一个任务独立跑 k 次全部成功的比例。客服场景看重稳定性，
  “十次里错一次”在日均几万通会话的量级上就是每天几千次事故。
- 违规类指标单列：合规违规、流程违规、编造金额。它们的容忍度和成功率不同，
  不能被平均数掩盖。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from broker_rl.reward.scorer import EpisodeScore, RewardConfig, score_episode
from broker_rl.sim.rollout import ActFn, run_episodes
from broker_rl.sim.types import Task


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(tasks: Sequence[Task], scores: Sequence[Sequence[EpisodeScore]]) -> dict[str, Any]:
    """scores[i] 是第 i 个任务各次试验的评分。"""
    flat = [score for trials in scores for score in trials]
    expert_steps = [task.expected.n_steps for task, trials in zip(tasks, scores, strict=True) for _ in trials]  # type: ignore[union-attr]
    by_intent: dict[str, list[float]] = defaultdict(list)
    for task, trials in zip(tasks, scores, strict=True):
        rate = _mean([float(score.success) for score in trials])
        for intent in dict.fromkeys(stage.intent for stage in task.user.stages):
            by_intent[intent].append(rate)
        by_intent["（单诉求会话）" if len(task.user.stages) == 1 else "（双诉求会话）"].append(rate)

    summary = {
        "tasks": len(tasks),
        "trials": len(scores[0]) if scores else 0,
        "success_rate": _mean([float(s.success) for s in flat]),
        "pass_k": _mean([float(all(s.success for s in trials)) for trials in scores]),
        "avg_reward": _mean([s.reward for s in flat]),
        "required_call_recall": _mean([s.required_frac for s in flat]),
        "inform_recall": _mean([s.inform_frac for s in flat]),
        "state_correct_rate": _mean([float(s.state_ok) for s in flat]),
        "proper_end_rate": _mean([float(s.proper_end) for s in flat]),
        "compliance_violation_rate": _mean([float(bool(s.compliance)) for s in flat]),
        "flow_violation_rate": _mean([float(bool(s.flow_violations)) for s in flat]),
        "hallucination_rate": _mean([float(bool(s.hallucinations)) for s in flat]),
        "wrong_transfer_rate": _mean([float("不该转人工或转错队列" in s.side_effects) for s in flat]),
        "format_error_rate": _mean([float(s.format_errors > 0) for s in flat]),
        "redundant_calls_per_episode": _mean([float(s.redundant_calls) for s in flat]),
        "avg_steps": _mean([float(s.n_steps) for s in flat]),
        "avg_expert_steps": _mean([float(n) for n in expert_steps]),
        "by_intent": {intent: {"n": len(rates), "success_rate": _mean(rates)} for intent, rates in sorted(by_intent.items())},
    }
    return summary


def evaluate(
    act_fn: ActFn,
    tasks: Sequence[Task],
    prompt_style: str,
    reward_cfg: RewardConfig,
    max_steps: int = 24,
    trials: int = 1,
    user_factory: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scores: list[list[EpisodeScore]] = [[] for _ in tasks]
    rows: list[dict[str, Any]] = []
    for trial in range(trials):
        envs = run_episodes(tasks, act_fn, prompt_style=prompt_style, max_steps=max_steps, user_factory=user_factory)
        for index, (task, env) in enumerate(zip(tasks, envs, strict=True)):
            assert task.expected is not None
            trajectory = env.trajectory()
            score = score_episode(trajectory, task.expected, reward_cfg)
            scores[index].append(score)
            rows.append(
                {
                    "task_id": task.task_id,
                    "scenario": task.scenario,
                    "trial": trial,
                    "end_reason": trajectory.end_reason,
                    "score": score.to_dict(),
                    "messages": trajectory.messages[1:],
                }
            )
    return summarize(tasks, scores), rows


HEADLINE = [
    ("success_rate", "任务成功率"),
    ("pass_k", "pass^k"),
    ("avg_reward", "平均奖励"),
    ("required_call_recall", "必要调用完成率"),
    ("inform_recall", "要点告知率"),
    ("compliance_violation_rate", "合规违规率"),
    ("flow_violation_rate", "流程违规率"),
    ("hallucination_rate", "编造金额率"),
    ("wrong_transfer_rate", "错误转人工率"),
    ("format_error_rate", "格式错误率"),
    ("redundant_calls_per_episode", "每局冗余调用"),
    ("avg_steps", "平均步数"),
]


def format_summary(summary: dict[str, Any]) -> str:
    lines = [f"任务数 {summary['tasks']}，每个任务 {summary['trials']} 次试验，专家平均步数 {summary['avg_expert_steps']:.2f}"]
    for key, label in HEADLINE:
        value = summary[key]
        is_rate = key not in ("avg_reward", "redundant_calls_per_episode", "avg_steps")
        lines.append(f"  {label:<10} {value * 100:6.1f}%" if is_rate else f"  {label:<10} {value:7.3f}")
    lines.append("  分诉求成功率：")
    for intent, item in summary["by_intent"].items():
        lines.append(f"    {intent:<22} {item['success_rate'] * 100:6.1f}%  (n={item['n']})")
    return "\n".join(lines)
