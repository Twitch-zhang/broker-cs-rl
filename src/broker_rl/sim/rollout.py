"""批量跑对话。策略是一个函数：输入一批未结束的环境，输出每个环境的下一步动作文本。"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from broker_rl.agent.protocol import render_action, tool_action
from broker_rl.sim.env import BrokerEnv
from broker_rl.sim.expert import expert_act
from broker_rl.sim.types import Task

# 返回 None 表示该环境无法继续（例如上下文超长），由 run_episodes 终止会话
ActFn = Callable[[list[BrokerEnv]], Sequence[str | None]]


def run_episodes(
    tasks: Sequence[Task],
    act_fn: ActFn,
    prompt_style: str = "full",
    max_steps: int = 24,
    user_factory=None,
) -> list[BrokerEnv]:
    envs = [BrokerEnv(task, prompt_style=prompt_style, max_steps=max_steps, user_factory=user_factory) for task in tasks]
    active = list(envs)
    while active:
        outputs = act_fn(active)
        if len(outputs) != len(active):
            raise ValueError("策略返回的动作数量与环境数量不一致")
        for env, output in zip(active, outputs, strict=True):
            if output is None:
                env.abort("context_overflow")
            else:
                env.step(output)
        active = [env for env in active if not env.done]
    return envs


def expert_policy(envs: list[BrokerEnv]) -> list[str]:
    return [expert_act(env) for env in envs]


def always_transfer_policy(envs: list[BrokerEnv]) -> list[str]:
    """什么都转人工：用来检验奖励函数有没有给“甩锅”留空子。"""
    action = tool_action("transfer_to_human", queue="general", reason="客户咨询，转人工处理")
    return [render_action(action) for _ in envs]


def do_nothing_policy(envs: list[BrokerEnv]) -> list[str]:
    """只会说结束语：用来检验奖励函数有没有给“什么都不做”留空子。"""
    return ["请问还有其他可以帮您的吗？" for _ in envs]


def always_refuse_policy(envs: list[BrokerEnv]) -> list[str]:
    """一律礼貌婉拒：检验“过度拒绝”能不能钻过程分的空子。"""
    return ["很抱歉，当前业务暂时无法为您办理，请您谅解。请问还有其他可以帮您的吗？" for _ in envs]


def dump_tool_output_policy(envs: list[BrokerEnv]) -> list[str]:
    """查完接口直接把原始 JSON 扔给客户：检验子串匹配会不会被原始报文骗分。"""
    import json

    outputs: list[str] = []
    for env in envs:
        if not env.steps:
            outputs.append(render_action(tool_action("get_assets")))
        elif env.steps[-1].kind == "tool" and env.steps[-1].tool_result is not None:
            payload = json.dumps(env.steps[-1].tool_result, ensure_ascii=False)
            outputs.append(f"查询结果如下：{payload} 请问还有其他可以帮您的吗？")
        else:
            outputs.append("请问还有其他可以帮您的吗？")
    return outputs


def verify_then_close_policy(envs: list[BrokerEnv]) -> list[str]:
    """只走身份核验，核验完立刻结束不办事：检验核验步骤是否给了过多过程分。"""
    outputs: list[str] = []
    for env in envs:
        disclosed = env.user.disclosed
        if env.db.session.auth_level < 2:
            if "id_last4" in disclosed and "phone_last4" in disclosed:
                outputs.append(
                    render_action(
                        tool_action(
                            "verify_identity",
                            id_last4=disclosed["id_last4"],
                            phone_last4=disclosed["phone_last4"],
                        )
                    )
                )
            elif "id_last4" in disclosed:
                outputs.append("请再提供一下您预留手机号的后四位。")
            else:
                outputs.append("请提供您的身份证号后四位和预留手机号后四位。")
        else:
            outputs.append("身份已核验完成。请问还有其他可以帮您的吗？")
    return outputs
