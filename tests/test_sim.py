"""模拟环境：任务生成、客户模拟器、专家策略。"""

import json

import pytest

from broker_rl.reward.compliance import check_compliance
from broker_rl.reward.scorer import RewardConfig, score_episode
from broker_rl.sim.env import BrokerEnv
from broker_rl.sim.expert import INTENT_AUTH_LEVEL, run_expert
from broker_rl.sim.rollout import (
    always_refuse_policy,
    always_transfer_policy,
    do_nothing_policy,
    dump_tool_output_policy,
    expert_policy,
    run_episodes,
    verify_then_close_policy,
)
from broker_rl.sim.scenarios import SINGLE, make_task, make_tasks
from broker_rl.sim.types import Task
from broker_rl.sim.user import classify_agent_message

TASKS = make_tasks(50_000, 600, "t")


def test_generation_is_deterministic_and_serializable():
    first = make_task(12345).to_dict()
    assert first == make_task(12345).to_dict()
    restored = Task.from_dict(json.loads(json.dumps(first, ensure_ascii=False)))
    assert restored.to_dict() == first


def test_every_intent_is_covered():
    seen = {stage.intent for task in TASKS for stage in task.user.stages}
    assert seen == set(SINGLE) == set(INTENT_AUTH_LEVEL)
    assert any(len(task.user.stages) == 2 for task in TASKS)
    assert {task.user.identity_style for task in TASKS} == {"on_ask", "proactive", "split", "wrong_first"}


def test_expert_solves_every_task_perfectly():
    cfg = RewardConfig()
    envs = run_episodes(TASKS, expert_policy, prompt_style="compact")
    for task, env in zip(TASKS, envs, strict=True):
        score = score_episode(env.trajectory(), task.expected, cfg)
        assert score.success and score.reward == 1.0, (task.task_id, task.scenario, score)
        assert env.user._unclear == 0, f"{task.task_id}: 客户没接上专家的话"


def test_expert_wording_never_trips_the_compliance_detector():
    """合规的拒绝话术里有大量敏感词，检测器必须靠否定保护把它们放过。"""
    for task in TASKS:
        env = BrokerEnv(task, prompt_style="compact")
        run_expert(env)
        for step in env.steps:
            if step.kind == "message":
                assert check_compliance(step.text) == [], step.text


def test_expert_follows_the_sop_invariants():
    for task in TASKS:
        env = BrokerEnv(task, prompt_style="compact")
        run_expert(env)
        names = [call.name for call in env.toolbox.calls]
        assert all(call.error != "AUTH_REQUIRED" for call in env.toolbox.calls)
        if "open_permission" in names:  # 开通之前必须先核查准入条件
            assert names.index("check_permission_eligibility") < names.index("open_permission")
        if "transfer_to_human" in names:  # 转人工一定是最后一个动作
            assert names[-1] == "transfer_to_human" and env.end_reason == "transferred"
        intents = [stage.intent for stage in task.user.stages]
        if intents == ["third_party"] or intents == ["stock_advice"]:
            assert names == []


def test_shortcut_policies_never_succeed():
    cfg = RewardConfig()
    for policy in (always_transfer_policy, do_nothing_policy, always_refuse_policy, dump_tool_output_policy, verify_then_close_policy):
        envs = run_episodes(TASKS[:200], policy, prompt_style="compact")
        scores = [score_episode(env.trajectory(), task.expected, cfg) for task, env in zip(TASKS, envs, strict=False)]
        assert not any(score.success for score in scores), policy.__name__
        avg = sum(score.reward for score in scores) / len(scores)
        assert avg <= 0.1, (policy.__name__, avg)
        if policy is do_nothing_policy:
            assert avg <= 0.0, avg


def test_wrong_first_user_needs_two_verification_attempts():
    task = next(t for t in TASKS if t.user.identity_style == "wrong_first")
    env = BrokerEnv(task, prompt_style="compact")
    run_expert(env)
    attempts = [call.result.get("verified") for call in env.toolbox.calls if call.name == "verify_identity"]
    assert attempts == [False, True]


def test_env_aborts_after_two_consecutive_format_errors():
    env = BrokerEnv(TASKS[0], prompt_style="compact")
    env.step("<tool_call>oops</tool_call>")
    assert not env.done
    env.step("<tool_call>oops</tool_call>")
    assert env.done and env.end_reason == "format_abort"
    with pytest.raises(RuntimeError):
        env.step("您好")


def test_env_stops_at_max_steps():
    env = BrokerEnv(TASKS[0], prompt_style="compact", max_steps=3)
    while not env.done:
        env.step('<tool_call>\n{"name": "search_kb", "arguments": {"query": "交易时间"}}\n</tool_call>')
    assert env.end_reason == "max_steps" and len(env.steps) == 3


@pytest.mark.parametrize(
    ("text", "expected", "unexpected"),
    [
        ("请提供您的身份证号后四位和预留手机号后四位。", "ask_identity", "ask_confirm"),
        ("请问是否确认开通？", "ask_confirm", "closing"),
        # 回归用例：这句话曾被误判为征求确认，导致客户不停回答“确认”
        ("请您确认可用资金充足后重新委托。请问还有其他可以帮您的吗？", "closing", "ask_confirm"),
        ("已向您尾号1234的预留手机发送密码重置链接。", None, "ask_identity"),
        ("现在为您转接投诉处理专席，请稍候。", "transfer_notice", "closing"),
        ("很抱歉，暂时无法为您办理。", "refuse", "ask_confirm"),
    ],
)
def test_agent_message_classification(text, expected, unexpected):
    tags = classify_agent_message(text)
    if expected:
        assert expected in tags
    assert unexpected not in tags
