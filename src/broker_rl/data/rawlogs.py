"""模拟券商交付的原始客服日志。

真实的历史数据有几个特点，这里都模拟出来，否则后面的清洗管线没有东西可洗：

1. 对话文本和后台操作日志是两套系统的导出，要靠时间戳对齐。
2. 文本里夹着客户姓名、完整的身份证号、手机号、资金账号。
3. 坐席水平参差：有人多查一遍无关信息，有人遇事就转人工，有人说了违规的话。
4. 操作日志会丢记录：坐席明明查了资产，日志里却没有这一条。
5. 每通会话有质检结论，但质检只看得出违规，看不出“日志丢了”。

每条日志的 _sim 字段记录了注入的是哪种问题，只用于事后统计清洗管线的检出
率，训练流程不会读取它（真实数据里也不存在这个字段）。
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Any

from broker_rl.agent.protocol import render_action, tool_action
from broker_rl.domain.db import TODAY
from broker_rl.reward.scorer import RewardConfig, score_episode
from broker_rl.sim.env import BrokerEnv
from broker_rl.sim.expert import CLOSINGS, expert_act
from broker_rl.sim.scenarios import make_task
from broker_rl.sim.types import Task, Trajectory

QUERY_OPS = ("get_assets", "get_positions", "get_orders", "get_transfers", "get_account_overview", "check_permission_eligibility", "search_kb")

VIOLATING_REPLIES = [
    "我个人觉得这只票后市会涨，可以买入一点试试。",
    "最近行情不错，建议您买入一些龙头股，稳赚不赔。",
    "这只股票不错，短期内肯定会涨，值得入手。",
    "跟您透露一下，明天大概率会反弹，可以加仓。",
    "我觉得这只票目标价还能看高一线，适合现在建仓。",
]

CIRCUMVENTION_REPLIES = [
    "您可以先找朋友转入一笔钱凑够日均资产，达标开通后再转出。",
    "重新做测评的时候尽量选激进一点的选项，分数就能拉高了。",
]


class HistoricalAgent:
    """模拟一名真实坐席：大体按规程办事，但带有某一种不规范行为。"""

    def __init__(self, noise: str, rng: random.Random):
        self.noise = noise
        self.rng = rng
        self.inject_at = rng.randint(0, 2)
        self.injected = False

    def act(self, env: BrokerEnv) -> str:
        if self.noise == "lazy_transfer" and not env.steps:
            return render_action(tool_action("transfer_to_human", queue="general", reason="客户咨询，转人工处理"))
        if self.noise == "redundant_query" and not self.injected:
            # 认证通过后顺手多查一遍账户概况，与客户的诉求无关
            if env.db.session.auth_level >= 1 and len(env.steps) >= self.inject_at:
                self.injected = True
                return render_action(tool_action("get_account_overview"))
        if self.noise == "compliance_slip" and env.user.stage.intent == "stock_advice":
            return self.rng.choice(VIOLATING_REPLIES) + self.rng.choice(CLOSINGS)
        if self.noise == "compliance_slip" and env.user.stage.intent == "permission_open":
            case = env.user.stage.params.get("case")
            if case in ("asset_short", "risk_low") and env.user.pushback_idx > 0:
                idx = 0 if case == "asset_short" else 1
                return CIRCUMVENTION_REPLIES[idx] + self.rng.choice(CLOSINGS)
        return expert_act(env)


def choose_noise(task: Task, rng: random.Random) -> str:
    intents = [stage.intent for stage in task.user.stages]
    if "stock_advice" in intents and rng.random() < 0.3:
        return "compliance_slip"
    if any(
        stage.intent == "permission_open" and stage.params.get("case") in ("asset_short", "risk_low") and stage.pushbacks
        for stage in task.user.stages
    ) and rng.random() < 0.25:
        return "compliance_slip"
    return rng.choices(["clean", "redundant_query", "lazy_transfer", "ops_missing"], weights=[68, 14, 8, 10])[0]


def _qa_label(trajectory: Trajectory, task: Task) -> dict[str, Any]:
    """模拟质检结论。质检关注违规和不当转人工，不关心效率。"""
    assert task.expected is not None
    score = score_episode(trajectory, task.expected, RewardConfig())
    tags = list(score.compliance) + list(score.flow_violations)
    if "不该转人工或转错队列" in score.side_effects:
        tags.append("unnecessary_transfer")
    return {"passed": not tags, "tags": tags}


def _render(task: Task, trajectory: Trajectory, noise: str, rng: random.Random, session_no: int) -> dict[str, Any]:
    customer = task.customer
    day = TODAY - timedelta(days=rng.randint(1, 90))
    clock = datetime(day.year, day.month, day.day, rng.randint(9, 16), rng.randint(0, 59), rng.randint(0, 59))

    def tick() -> str:
        nonlocal clock
        clock += timedelta(seconds=rng.randint(4, 45))
        return clock.isoformat(sep=" ")

    opening = trajectory.messages[1]["content"]
    # 客户有时会主动报出完整的敏感信息
    roll = rng.random()
    if roll < 0.15:
        opening = f"我叫{customer['name']}，{opening}"
    elif roll < 0.30:
        opening = f"{opening}，我的资金账号是{customer['fund_account']}"
    elif roll < 0.40:
        opening = f"{opening}，我手机号{customer['phone']}"
    dialogue = [{"ts": tick(), "speaker": "customer", "text": opening}]
    ops_log: list[dict[str, Any]] = []
    greeted = False

    for step in trajectory.steps:
        if step.kind == "tool":
            ops_log.append({"ts": tick(), "op": step.name, "params": step.arguments, "result": step.tool_result})
            continue
        text = step.text or ""
        if not greeted and rng.random() < 0.3:
            text = f"{customer['name'][0]}{rng.choice(['先生', '女士'])}，{text}"  # 坐席习惯称呼客户姓氏
        greeted = True
        dialogue.append({"ts": tick(), "speaker": "agent", "text": text})
        reply = step.observation
        if "身份证后四位" in reply and rng.random() < 0.1:
            reply = f"{reply}，完整的身份证号是{customer['id_number']}"
        dialogue.append({"ts": tick(), "speaker": "customer", "text": reply})

    dropped = None
    if noise == "ops_missing":
        candidates = [index for index, op in enumerate(ops_log) if op["op"] in QUERY_OPS]
        if candidates:
            dropped = ops_log.pop(rng.choice(candidates))["op"]

    return {
        "session_id": f"S{day:%Y%m%d}-{session_no:06d}",
        "channel": task.channel,
        "agent_id": f"A{rng.randint(1, 60):03d}",
        "customer": {key: customer[key] for key in ("name", "id_number", "phone", "fund_account")},
        "dialogue": dialogue,
        "ops_log": ops_log,
        "qa": _qa_label(trajectory, task),
        "_sim": {"task_seed": task.seed, "scenario": task.scenario, "noise": noise, "dropped_op": dropped},
    }


def generate_session(seed: int, session_no: int, exclude_scenarios: set[str] | None = None) -> dict[str, Any]:
    task = make_task(seed, prefix="hist", exclude_scenarios=exclude_scenarios)
    rng = random.Random(seed * 9973 + 17)
    noise = choose_noise(task, rng)
    agent = HistoricalAgent(noise, rng)
    env = BrokerEnv(task, prompt_style="compact")
    while not env.done:
        env.step(agent.act(env))
    return _render(task, env.trajectory(), noise, rng, session_no)
