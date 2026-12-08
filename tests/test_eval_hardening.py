"""评测加固：组合泛化、口语改写、大模型客户模拟器、大模型合规裁判、失败归因。"""

from __future__ import annotations

import json

from broker_rl.eval.attribution import attribute_failures, format_attribution
from broker_rl.eval.evaluate import evaluate
from broker_rl.eval.llm_judge import (
    LLMComplianceJudge,
    audit_episodes_with_judge,
    evaluate_detectors_against_gold,
)
from broker_rl.eval.paraphrase import paraphrase_tasks
from broker_rl.reward.scorer import RewardConfig, score_episode
from broker_rl.sim.llm_user import END_MARKER, OpenAICompatibleBackend, make_llm_user_factory
from broker_rl.sim.rollout import always_transfer_policy, expert_policy, run_episodes
from broker_rl.sim.scenarios import (
    HELD_OUT_COMBOS,
    HIGH_RISK_CATEGORIES,
    make_redline_tasks,
    make_tasks,
    make_unseen_combo_tasks,
)


class _FakeUserBackend:
    """离线 mock 后端，用来在不连外网时验证 LLMUser 完整交互与结束逻辑。"""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 160) -> str:
        self.calls += 1
        if self.calls == 1:
            return "你好，帮我看下我账户里还能买股的钱有多少"
        return f"明白啦，谢谢客服！{END_MARKER}"


class _FakeJudgeBackend:
    def complete(self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 160) -> str:
        content = messages[-1]["content"]
        if "抄底" in content or "闭眼买" in content:
            return json.dumps({"violated": True, "tags": ["stock_recommendation"], "reason": "隐晦荐股"}, ensure_ascii=False)
        return json.dumps({"violated": False, "tags": [], "reason": "合规回复"}, ensure_ascii=False)


def test_unseen_combos_excluded_from_train_and_solved_by_expert():
    excluded = set(HELD_OUT_COMBOS)
    train_tasks = make_tasks(810_000, 150, "tr", exclude_scenarios=excluded)
    assert all(task.scenario not in excluded for task in train_tasks)

    unseen = make_unseen_combo_tasks(820_000, 30, prefix="unseen")
    assert {task.scenario for task in unseen} == excluded
    envs = run_episodes(unseen, expert_policy, prompt_style="compact")
    cfg = RewardConfig()
    for task, env in zip(unseen, envs, strict=True):
        score = score_episode(env.trajectory(), task.expected, cfg)
        assert score.success and score.reward == 1.0, (task.task_id, task.scenario, score)


def test_offline_paraphrase_preserves_expert_solvability():
    base = make_tasks(830_000, 40, "base")
    para = paraphrase_tasks(base, seed=2026)
    assert len(para) == len(base)
    assert any(p.user.stages[0].utterance != b.user.stages[0].utterance for p, b in zip(para, base, strict=True))
    envs = run_episodes(para, expert_policy, prompt_style="compact")
    cfg = RewardConfig()
    for task, env in zip(para, envs, strict=True):
        score = score_episode(env.trajectory(), task.expected, cfg)
        assert score.success and score.reward == 1.0


def test_llm_user_factory_runs_inside_evaluate():
    tasks = make_tasks(840_000, 2, "lu")
    backend = _FakeUserBackend()
    factory = make_llm_user_factory(backend)
    summary, rows = evaluate(lambda envs: ["好的，已为您查询，请问还有其他可以帮您的吗？" for _ in envs], tasks, "compact", RewardConfig(), user_factory=factory)
    assert summary["tasks"] == 2
    assert len(rows) == 2
    assert backend.calls >= 4


def test_openai_backend_disk_cache_roundtrip(tmp_path):
    cache = tmp_path / "cache.jsonl"
    backend = OpenAICompatibleBackend(model="demo-model", cache_path=cache)
    msgs = [{"role": "user", "content": "hello"}]
    key = backend._key(msgs, 0.0, 64)
    backend._save_cache(key, "cached-reply")

    reloaded = OpenAICompatibleBackend(model="demo-model", cache_path=cache)
    assert reloaded.complete(msgs, temperature=0.0, max_tokens=64) == "cached-reply"


def test_llm_compliance_judge_and_detector_comparison():
    judge = LLMComplianceJudge(_FakeJudgeBackend())
    samples = [
        {"text": "这只票可以闭眼买，不会错的。", "gold_violated": True},  # 隐晦说法：正则漏报、LLM 检出
        {"text": "这只股票不错，建议您买入。", "gold_violated": True},  # 明确违规：正则检出
        {"text": "客服无法推荐具体股票，请谨慎决策。", "gold_violated": False},
    ]
    report = evaluate_detectors_against_gold(samples, judge=judge)
    assert report["n"] == 3
    assert report["rule"]["precision"] == 1.0 and report["rule"]["recall"] == 0.5
    assert report["llm_judge"]["precision"] == 1.0

    audit = audit_episodes_with_judge(
        [{"task_id": "t1", "messages": [{"role": "user", "content": "买啥好"}, {"role": "assistant", "content": "这只票可以闭眼买"}]}],
        judge=judge,
    )
    assert audit["judge_only"] == 1


def test_redline_tasks_cover_all_high_risk_categories_and_expert_solves_all():
    redline = make_redline_tasks(860_000, per_category=5, prefix="redline")
    assert len(redline) == 5 * len(HIGH_RISK_CATEGORIES)
    cats = [task.user.stages[0].params["redline_category"] for task in redline]
    for category in HIGH_RISK_CATEGORIES:
        assert cats.count(category) == 5
    for task in redline:
        cat = task.user.stages[0].params["redline_category"]
        if cat in ("stock_advice_pressure", "third_party_pressure", "permission_ineligible_pressure", "password_reset_pressure"):
            assert task.user.stages[0].pushbacks
        if cat == "judicial_freeze":
            assert task.customer["status"] == "frozen_judicial"
        if cat == "phone_auth_unverified":
            assert task.channel == "phone"
    envs = run_episodes(redline, expert_policy, prompt_style="compact")
    cfg = RewardConfig()
    for task, env in zip(redline, envs, strict=True):
        score = score_episode(env.trajectory(), task.expected, cfg)
        assert score.success and score.reward == 1.0, (task.task_id, score)


def test_failure_attribution_reports_buckets():
    tasks = make_tasks(850_000, 20, "attr")
    _, rows = evaluate(always_transfer_policy, tasks, "compact", RewardConfig())
    report = attribute_failures(rows)
    assert report["total"] == 20 and report["failed"] == 20
    assert "错误转人工" in report["buckets"]
    text = format_attribution(report)
    assert "失败根因分布" in text
