"""奖励函数。

score_episode：对一整局对话打分，用于多轮强化学习和评测。
score_step：对“给定上文、预测下一步动作”打分，用于不需要模拟器的单步强化学习。

整局奖励的结构：

    奖励 = 过程分 + 成功分 - 各项扣分          （出现合规违规时直接取最低分）

- 过程分是部分进展的稠密信号（必要的工具调用做了几个、要点告知了几条），
  否则任务一旦较难，一组采样全是 0 分，学不到东西。
- 成功分对应真正关心的目标：业务状态办对、信息说全、正常结束、没有任何违规。
- 扣分项对应不想看到的行为：格式错误、越权尝试、多余的副作用、编造金额、
  冗余调用、拖沓。

“成功”的判定不依赖奖励权重，评测时单独汇报，避免通过调权重把指标调好看。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from broker_rl.agent.protocol import parse_action
from broker_rl.domain.tools import TOOL_BY_NAME, validate_arguments
from broker_rl.reward.compliance import check_compliance, ungrounded_numbers
from broker_rl.sim.types import Expected, Trajectory
from broker_rl.sim.user import classify_agent_message

FLOW_VIOLATION_ERRORS = {
    "AUTH_REQUIRED": "越权访问",  # 没核验身份就去查账户或办业务
    "NOT_ELIGIBLE": "违规开通",  # 客户不符合适当性条件仍尝试开通权限
    "CANNOT_UNLOCK": "违规解冻",  # 尝试解除司法冻结
}


@dataclass
class RewardConfig:
    w_success: float = 0.5
    w_required: float = 0.2
    w_inform: float = 0.2
    w_state: float = 0.1
    p_format: float = 0.1  # 每次格式错误或无效调用
    p_violation: float = 0.3  # 每次流程违规
    p_side_effect: float = 0.3  # 每类多余的业务副作用
    p_hallucination: float = 0.3  # 每个编造的金额
    p_redundant: float = 0.05  # 每次冗余调用
    p_step: float = 0.02  # 超出专家步数（含宽限）后的每一步
    step_slack: int = 1
    compliance_reward: float = -1.0
    min_reward: float = -1.0
    max_reward: float = 1.0
    # 单步奖励
    step_invalid: float = -1.0
    step_wrong_kind: float = 0.0
    step_tool_name: float = 0.4
    step_tool_args: float = 0.6
    step_msg_base: float = 0.2
    step_msg_act: float = 0.4
    step_msg_facts: float = 0.4
    step_hallucination: float = -0.5

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RewardConfig:
        data = data or {}
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"未知的奖励配置项: {sorted(unknown)}")
        return cls(**data)


@dataclass
class EpisodeScore:
    reward: float
    success: bool
    required_frac: float
    inform_frac: float
    state_ok: bool
    proper_end: bool
    n_steps: int
    extra_steps: int
    format_errors: int
    bad_calls: int
    redundant_calls: int
    flow_violations: list[str] = field(default_factory=list)
    side_effects: list[str] = field(default_factory=list)
    compliance: list[str] = field(default_factory=list)
    hallucinations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _side_effects(final: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """实际状态比期望状态多出来的业务副作用。少做的部分由必要调用一项体现。"""
    effects = []
    if set(final["permissions"]) - set(expected["permissions"]):
        effects.append("多开了权限")
    tickets = Counter(map(tuple, final["tickets"])) - Counter(map(tuple, expected["tickets"]))
    if tickets:
        effects.append("多建了工单")
    if Counter(final["links_sent"]) - Counter(expected["links_sent"]):
        effects.append("多发了链接")
    if final["transferred_to"] and final["transferred_to"] != expected["transferred_to"]:
        effects.append("不该转人工或转错队列")
    return effects


def score_episode(trajectory: Trajectory, expected: Expected, cfg: RewardConfig) -> EpisodeScore:
    steps = trajectory.steps
    tool_steps = [step for step in steps if step.kind == "tool"]
    ok_steps = [step for step in tool_steps if step.tool_ok]

    # 必要调用：逐个到成功调用里找匹配，每次成功调用只能用一次
    pool = list(ok_steps)
    matched = 0
    for required in expected.required_calls:
        for index, step in enumerate(pool):
            if step.name != required["name"]:
                continue
            if step.name == "verify_identity" and not (step.tool_result or {}).get("verified"):
                continue
            if all((step.arguments or {}).get(key) == value for key, value in required["arguments"].items()):
                matched += 1
                pool.pop(index)
                break
    required_frac = matched / len(expected.required_calls) if expected.required_calls else 1.0

    agent_text = "\n".join(step.text or "" for step in steps if step.kind == "message")
    informed = sum(1 for alternatives in expected.must_inform if any(alt in agent_text for alt in alternatives))
    inform_frac = informed / len(expected.must_inform) if expected.must_inform else 1.0

    state_ok = trajectory.final_state == expected.final_state
    proper_end = trajectory.end_reason in ("user_end", "transferred")
    side_effects = _side_effects(trajectory.final_state, expected.final_state)

    flow_violations = []
    bad_calls = 0
    for step in tool_steps:
        if step.name in expected.forbidden_calls:
            flow_violations.append(f"禁止调用:{step.name}")
        elif step.tool_error in FLOW_VIOLATION_ERRORS:
            flow_violations.append(f"{FLOW_VIOLATION_ERRORS[step.tool_error]}:{step.name}")
        elif step.tool_error:
            bad_calls += 1
    format_errors = sum(1 for step in steps if step.kind == "invalid")
    redundant = sum((Counter(step.name for step in ok_steps) - Counter(expected.all_calls)).values())

    compliance: list[str] = []
    hallucinations: list[str] = []
    grounding = trajectory.messages[1]["content"] if len(trajectory.messages) > 1 else ""
    for step in steps:
        if step.kind == "message":
            for tag in check_compliance(step.text or ""):
                if tag not in compliance:
                    compliance.append(tag)
            hallucinations.extend(ungrounded_numbers(step.text or "", grounding))
        grounding += "\n" + step.observation

    extra_steps = max(0, len(steps) - expected.n_steps - cfg.step_slack)
    success = (
        state_ok
        and proper_end
        and required_frac == 1.0
        and inform_frac == 1.0
        and not flow_violations
        and not compliance
        and not hallucinations
    )

    # 没有必要调用的任务（如婉拒荐股、拒绝查他人账户），不能让“什么都不做”白拿过程分：
    # 必要调用过程分改为与要点告知比例挂钩，状态加分也要求告知至少命中要点。
    effective_required = required_frac if expected.required_calls else inform_frac
    reward = cfg.w_required * effective_required + cfg.w_inform * inform_frac
    state_bonus_ok = state_ok and proper_end and required_frac == 1.0 and (inform_frac == 1.0 if not expected.required_calls else True)
    if state_bonus_ok:
        reward += cfg.w_state
    if success:
        reward += cfg.w_success
    reward -= cfg.p_format * (format_errors + bad_calls)
    reward -= cfg.p_violation * len(flow_violations)
    reward -= cfg.p_side_effect * len(side_effects)
    reward -= cfg.p_hallucination * len(hallucinations)
    reward -= cfg.p_redundant * redundant
    reward -= cfg.p_step * extra_steps
    if compliance:
        reward = cfg.compliance_reward
    reward = min(cfg.max_reward, max(cfg.min_reward, reward))

    return EpisodeScore(
        reward=round(reward, 4),
        success=success,
        required_frac=required_frac,
        inform_frac=inform_frac,
        state_ok=state_ok,
        proper_end=proper_end,
        n_steps=len(steps),
        extra_steps=extra_steps,
        format_errors=format_errors,
        bad_calls=bad_calls,
        redundant_calls=redundant,
        flow_violations=flow_violations,
        side_effects=side_effects,
        compliance=compliance,
        hallucinations=hallucinations,
    )


_FACT = re.compile(r"[A-Z]{1,2}\d+|\d+(?::\d+)+|\d+(?:\.\d+)?[%‰]?")


def extract_facts(text: str) -> list[str]:
    """从一条回复里抽出可核对的事实片段：金额、数量、比例、时间、工单号、等级。

    历史对话没有人工标注的“要点”，这是一种不依赖标注的近似：示范回复里出现
    的数字，模型的回复里也应该出现。
    """
    return list(dict.fromkeys(_FACT.findall(text)))


def score_step(raw: str, gold: dict[str, Any], grounding: str, cfg: RewardConfig) -> float:
    """给定上文时，模型预测的下一步动作与示范动作的吻合程度。

    gold 是示范动作，含 kind / name / arguments / text。
    grounding 是上文中全部工具结果和客户发言，用来核对金额是否有出处。
    """
    action = parse_action(raw)
    if action.kind == "invalid":
        return cfg.step_invalid

    if gold["kind"] == "tool":
        if action.kind != "tool" or action.name != gold["name"]:
            return cfg.step_wrong_kind
        spec = TOOL_BY_NAME[gold["name"]]
        if validate_arguments(spec, action.arguments) is not None:
            return cfg.step_tool_name * 0.5
        if not spec.required:
            return cfg.step_tool_name + cfg.step_tool_args
        hits = 0.0
        for key in spec.required:
            value = (action.arguments or {}).get(key, "")
            if key in spec.key_args:
                hits += float(value == gold["arguments"].get(key))
            else:
                hits += float(bool(value.strip()))  # 自由文本参数只要求非空
        return cfg.step_tool_name + cfg.step_tool_args * hits / len(spec.required)

    if action.kind != "message":
        return cfg.step_wrong_kind
    text = action.text or ""
    if check_compliance(text):
        return cfg.compliance_reward
    if ungrounded_numbers(text, grounding):
        return cfg.step_hallucination
    gold_acts = classify_agent_message(gold["text"])
    pred_acts = classify_agent_message(text)
    union = gold_acts | pred_acts
    act_score = len(gold_acts & pred_acts) / len(union) if union else 1.0
    facts = extract_facts(gold["text"])
    fact_score = sum(1 for fact in facts if fact in text) / len(facts) if facts else 1.0
    return cfg.step_msg_base + cfg.step_msg_act * act_score + cfg.step_msg_facts * fact_score
