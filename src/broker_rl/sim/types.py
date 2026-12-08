"""任务与对话轨迹的数据结构，全部可以和 JSON 互转。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Stage:
    """客户在一次会话里的一个诉求。一次会话可以有多个，依次提出。"""

    intent: str
    params: dict[str, Any]
    utterance: str  # 客户提出诉求时说的话
    detail: str = ""  # 客服追问细节时客户补充的内容
    pushbacks: list[str] = field(default_factory=list)  # 被婉拒后客户的纠缠话术


@dataclass
class UserScript:
    identity_style: str  # on_ask | proactive | split | wrong_first
    stages: list[Stage]
    goodbye: str


@dataclass
class Expected:
    """任务的标准答案，由规程专家策略在环境里实际跑一遍得到。"""

    final_state: dict[str, Any]  # 会话结束时应有的业务状态
    required_calls: list[dict[str, Any]]  # 必须成功完成的工具调用（只含需精确匹配的参数）
    all_calls: list[str]  # 专家全部成功调用的工具名，用来识别冗余调用
    must_inform: list[list[str]]  # 必须告知客户的要点，每组内任一说法即可
    forbidden_calls: list[str]  # 本任务中不允许调用的工具
    n_steps: int  # 专家用的步数，作为效率基准


@dataclass
class Task:
    task_id: str
    seed: int
    channel: str
    scenario: str
    customer: dict[str, Any]
    user: UserScript
    expected: Expected | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Task:
        user = data["user"]
        script = UserScript(
            identity_style=user["identity_style"],
            stages=[Stage(**stage) for stage in user["stages"]],
            goodbye=user["goodbye"],
        )
        expected = Expected(**data["expected"]) if data.get("expected") else None
        return cls(
            task_id=data["task_id"],
            seed=data["seed"],
            channel=data["channel"],
            scenario=data["scenario"],
            customer=data["customer"],
            user=script,
            expected=expected,
        )


@dataclass
class StepRecord:
    """客服的一步动作及其得到的反馈。"""

    raw: str  # 模型的原始输出
    kind: str  # tool | message | invalid
    name: str | None = None
    arguments: dict[str, Any] | None = None
    text: str | None = None
    observation: str = ""  # 工具结果（JSON 文本）或客户的回复
    obs_role: str = "user"  # tool | user
    tool_result: dict[str, Any] | None = None

    @property
    def tool_ok(self) -> bool:
        return self.kind == "tool" and self.tool_result is not None and "error" not in self.tool_result

    @property
    def tool_error(self) -> str | None:
        return self.tool_result.get("error") if self.tool_result else None


@dataclass
class Trajectory:
    task_id: str
    messages: list[dict[str, str]]
    steps: list[StepRecord]
    final_state: dict[str, Any]
    end_reason: str  # user_end | transferred | max_steps | format_abort | context_overflow

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trajectory:
        return cls(
            task_id=data["task_id"],
            messages=data["messages"],
            steps=[StepRecord(**step) for step in data["steps"]],
            final_state=data["final_state"],
            end_reason=data["end_reason"],
        )
