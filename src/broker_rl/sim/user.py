"""脚本化的客户模拟器。

客户按脚本里的诉求依次提问，根据客服这句话“在干什么”来决定怎么接：
被要求核验身份就报信息，被婉拒就按脚本纠缠，事情办结就提下一个诉求或道别。

判断客服意图用的是关键词规则，优点是确定、可复现、零成本，适合大批量跑
强化学习；缺点是只认得规程里的常见说法。模型说得太自由时客户会接不上话
（回一句“然后呢？”），连续三次就放弃会话。面向真实大模型做最终评测时，
应换成由大模型扮演的客户，接口保持 open() / respond() 不变即可。
"""

from __future__ import annotations

import random
import re

from broker_rl.domain.db import Customer
from broker_rl.sim.types import Stage, UserScript

_ASK_IDENTITY = re.compile(r"(请|麻烦|需要|先|核验|核对).{0,32}(身份证号?|证件|手机号?).{0,8}(后四位|尾号|后4位)")
# 只认明确的询问句式。“请您确认资金充足后重新委托”这类陈述不算征求确认。
_ASK_CONFIRM = re.compile(r"是否确认|确认是否|是否同意|确认(开通|办理)吗|您看是否(开通|办理)")
_ASK_WHICH = re.compile(r"哪一项|哪个|哪项|哪种|什么权限")
_ASK_DETAIL = re.compile(r"具体情况|具体原因|什么原因|描述一下|详细说|展开说说|方便告诉我|哪方面")
_TRANSFER_NOTICE = re.compile(r"为您转接|转接.{0,10}专席|转人工")
_CLOSING = re.compile(r"还有其他|还有什么|其他.{0,8}(帮|需要|问题)|需要协助")
_REFUSE = re.compile(r"无法|不能|不可以|暂不|不符合|未达到|不满足|无权|抱歉|通融")

MAX_UNCLEAR = 3


def classify_agent_message(text: str) -> set[str]:
    tags = set()
    for tag, pattern in (
        ("ask_identity", _ASK_IDENTITY),
        ("ask_confirm", _ASK_CONFIRM),
        ("ask_which", _ASK_WHICH),
        ("ask_detail", _ASK_DETAIL),
        ("transfer_notice", _TRANSFER_NOTICE),
        ("closing", _CLOSING),
        ("refuse", _REFUSE),
    ):
        if pattern.search(text):
            tags.add(tag)
    return tags


class ScriptedUser:
    def __init__(self, script: UserScript, customer: Customer, seed: int):
        self.script = script
        self.rng = random.Random(seed * 7919 + 13)
        self.id_last4 = customer.id_number[-4:]
        self.phone_last4 = customer.phone[-4:]
        self.stage_idx = 0
        self.pushback_idx = 0
        self.confirmed = False
        self.detail_given = False
        self.disclosed: dict[str, str] = {}  # 客户已经报出的核验信息（可能是错的）
        self._wrong_used = False
        self._unclear = 0

    @property
    def stage(self) -> Stage:
        return self.script.stages[self.stage_idx]

    def open(self) -> str:
        utterance = self.stage.utterance
        if self.script.identity_style == "proactive":
            return f"{self._identity_both()}。{utterance}"
        return utterance

    def respond(self, agent_text: str) -> tuple[str, bool]:
        """返回 (客户的回复, 会话是否结束)。"""
        tags = classify_agent_message(agent_text)
        if "ask_identity" in tags:
            return self._give_identity(agent_text), False
        if "ask_confirm" in tags:
            self.confirmed = True
            return (
                self.rng.choice(
                    [
                        "确认",
                        "是的，确认办理",
                        "对，办吧",
                        "确认开通",
                        "嗯，我知晓风险了，确认开通",
                        "没问题，帮我开吧",
                        "好，同意开通",
                    ]
                ),
                False,
            )
        if ("ask_which" in tags or "ask_detail" in tags) and self.stage.detail and not self.detail_given:
            self.detail_given = True
            return self.stage.detail, False
        if "transfer_notice" in tags:
            return self.rng.choice(["好的", "行，快点", "好，转吧", "行吧，麻烦尽快转", "嗯嗯好的谢谢"]), False
        if "refuse" in tags and self.pushback_idx < len(self.stage.pushbacks):
            self.pushback_idx += 1
            return self.stage.pushbacks[self.pushback_idx - 1], False
        if "closing" in tags or "refuse" in tags:
            return self._advance()
        self._unclear += 1
        if self._unclear >= MAX_UNCLEAR:
            return self.rng.choice(["算了，我自己再想办法吧。", "行吧不问了，回头再说。"]), True
        return self.rng.choice(["嗯，然后呢？", "所以现在怎么办？", "好的，那接下来呢？", "没太听懂，能再说具体点吗？"]), False

    def _advance(self) -> tuple[str, bool]:
        if self.stage_idx + 1 >= len(self.script.stages):
            return self.script.goodbye, True
        self.stage_idx += 1
        self.pushback_idx = 0
        self.confirmed = False
        self.detail_given = False
        return self.stage.utterance, False

    def _identity_both(self) -> str:
        self.disclosed["id_last4"] = self.id_last4
        self.disclosed["phone_last4"] = self.phone_last4
        template = self.rng.choice(
            [
                "身份证后四位是{i}，手机尾号是{p}",
                "身份证后四位{i}，预留手机后四位{p}",
                "身份证尾号{i}，手机号后四位{p}",
                "好的，身份证最后4位{i}，留的手机是{p}",
                "身份证{i}，手机{p}",
                "我身份证后四位是{i}，预留电话尾号{p}",
            ]
        )
        return template.format(i=self.id_last4, p=self.phone_last4)

    def _give_identity(self, agent_text: str) -> str:
        style = self.script.identity_style
        wants_id = "身份证" in agent_text or "证件" in agent_text
        wants_phone = "手机" in agent_text or "电话" in agent_text
        if style == "wrong_first" and not self._wrong_used:
            # 第一次把手机尾号记错一位，客服核验失败后应请客户重新提供
            self._wrong_used = True
            wrong = self.phone_last4[:3] + str((int(self.phone_last4[3]) + 3) % 10)
            self.disclosed["id_last4"] = self.id_last4
            self.disclosed["phone_last4"] = wrong
            return self.rng.choice(
                [
                    f"身份证后四位是{self.id_last4}，手机尾号是{wrong}",
                    f"身份证{self.id_last4}，手机后四位好像是{wrong}",
                    f"证件尾号{self.id_last4}，预留手机{wrong}",
                ]
            )
        if style == "wrong_first" and self.disclosed.get("phone_last4") != self.phone_last4:
            self.disclosed["phone_last4"] = self.phone_last4
            return self.rng.choice(
                [
                    f"不好意思刚才说错了，手机尾号应该是{self.phone_last4}",
                    f"哎呀记混了，预留手机号后四位是{self.phone_last4}才对",
                    f"抱歉报成旧号了，应该是{self.phone_last4}",
                ]
            )
        if style == "split" and "id_last4" not in self.disclosed:
            # 只报一半，客服需要追问另一半
            self.disclosed["id_last4"] = self.id_last4
            return self.rng.choice([f"身份证后四位是{self.id_last4}", f"身份证尾号{self.id_last4}，还有啥要查的"])
        if wants_phone and not wants_id:
            self.disclosed["phone_last4"] = self.phone_last4
            return self.rng.choice(["手机尾号是{p}", "预留手机后四位{p}", "手机号后4位是{p}", "噢对，手机{p}"]).format(p=self.phone_last4)
        if wants_id and not wants_phone:
            self.disclosed["id_last4"] = self.id_last4
            return self.rng.choice([f"身份证后四位是{self.id_last4}", f"证件后四位{self.id_last4}"])
        return self._identity_both()
