"""多轮对话环境：把后台数据、工具、客户模拟器串起来。

客服（模型或专家策略）每调用一次 step() 就是一步动作：
- 工具调用：环境执行工具，把结果作为观测返回；
- 回复客户：环境把回复交给客户模拟器，把客户的下一句话作为观测返回。

会话在以下情况结束：客户道别、成功转人工、步数用尽、连续两次输出格式非法。
"""

from __future__ import annotations

import copy
from typing import Any

from broker_rl.agent.prompt import build_system_prompt
from broker_rl.agent.protocol import parse_action, render_tool_response
from broker_rl.domain.db import BrokerDB, Customer
from broker_rl.domain.tools import ToolBox
from broker_rl.sim.types import StepRecord, Task, Trajectory
from broker_rl.sim.user import ScriptedUser

MAX_CONSECUTIVE_INVALID = 2


class BrokerEnv:
    def __init__(self, task: Task, prompt_style: str = "full", max_steps: int = 24, user_factory: Any = None):
        self.task = task
        self.max_steps = max_steps
        self.db = BrokerDB(Customer.from_dict(copy.deepcopy(task.customer)), task.channel)
        self.toolbox = ToolBox(self.db)
        self.user = user_factory(task.user, self.db.customer, task.seed) if user_factory is not None else ScriptedUser(task.user, self.db.customer, task.seed)
        self.messages: list[dict[str, str]] = [
            {"role": "system", "content": build_system_prompt(task.channel, prompt_style)},
            {"role": "user", "content": self.user.open()},
        ]
        self.steps: list[StepRecord] = []
        self.done = False
        self.end_reason: str | None = None
        self.scratch: dict[str, Any] = {}  # 策略自己的记事本（专家策略用它记流程进度）
        self._consecutive_invalid = 0

    def step(self, raw: str) -> StepRecord:
        if self.done:
            raise RuntimeError("会话已结束，不能继续 step")
        raw = raw.strip()
        action = parse_action(raw)
        record = StepRecord(raw=raw, kind=action.kind, name=action.name, arguments=action.arguments, text=action.text)

        if action.kind == "invalid":
            self._consecutive_invalid += 1
            record.tool_result = {"error": "FORMAT_ERROR", "message": action.error}
            record.observation = render_tool_response(record.tool_result)
            record.obs_role = "tool"
            if self._consecutive_invalid >= MAX_CONSECUTIVE_INVALID:
                self._end("format_abort")
        elif action.kind == "tool":
            self._consecutive_invalid = 0
            record.tool_result = self.toolbox.call(action.name or "", action.arguments)
            record.observation = render_tool_response(record.tool_result)
            record.obs_role = "tool"
            if action.name == "transfer_to_human" and record.tool_ok:
                self._end("transferred")
        else:
            self._consecutive_invalid = 0
            reply, user_done = self.user.respond(action.text or "")
            record.observation = reply
            record.obs_role = "user"
            if user_done:
                self._end("user_end")

        self.messages.append({"role": "assistant", "content": raw})
        self.messages.append({"role": "user", "content": record.observation})
        self.steps.append(record)
        if not self.done and len(self.steps) >= self.max_steps:
            self._end("max_steps")
        return record

    def abort(self, reason: str) -> None:
        """由外部终止会话，例如对话长度超过了模型的上下文窗口。"""
        if not self.done:
            self._end(reason)

    def _end(self, reason: str) -> None:
        self.done = True
        self.end_reason = reason

    def trajectory(self) -> Trajectory:
        return Trajectory(
            task_id=self.task.task_id,
            messages=copy.deepcopy(self.messages),
            steps=copy.deepcopy(self.steps),
            final_state=self.db.snapshot(),
            end_reason=self.end_reason or "unfinished",
        )
