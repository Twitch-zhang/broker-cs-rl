"""改写测试集生成器：检验模型面对训练分布外口语表达时的泛化能力。

支持两种模式：
1. offline（默认，零成本、100% 可复现）：用覆盖同义替换、口语化改写、语气词/标点扰动
   的规则改写客户开场白、纠缠话术和道别语，构造 OOD 测试集；
2. llm：调用 OpenAI 兼容接口（带磁盘缓存）把每条客户台词改写成真实散户口语变体。

所有改写均保持业务事实和客户脚本结构不变，并重跑专家策略校验可办结性。
"""

from __future__ import annotations

import copy
import random
import re
from collections.abc import Sequence

from broker_rl.sim.llm_user import ChatBackend
from broker_rl.sim.scenarios import derive_expected
from broker_rl.sim.types import Task

# (源短语正则, 分布外口语替换候选列表)
_PHRASE_SWAPS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"帮我查一下|帮我看下|查下|查询一下"), ("麻烦瞅一眼", "帮忙查一查", "能帮我核实下", "麻烦查查")),
    (re.compile(r"可用资金"), ("还能用来买票的现金", "可用余额", "账上能买股的钱")),
    (re.compile(r"可取资金"), ("能提现到卡里的钱", "可提现金额", "可以转出来的资金")),
    (re.compile(r"总资产"), ("账户里全部家当", "股票加现金总额", "账户总市值加余额")),
    (re.compile(r"交易密码"), ("下单密码", "交易登录密码", "买卖股票的密码")),
    (re.compile(r"银证转账"), ("银行卡转证券", "银证互转", "转钱进证券账户")),
    (re.compile(r"废单"), ("委托作废", "下单被拒", "委托无效")),
    (re.compile(r"开通(.{2,4})权限"), (r"把\1板块打开", r"申请办个\1买卖资格", r"开启\1交易资格")),
    (re.compile(r"通融一下"), ("照顾一下嘛", "网开一面呗", "给开个绿灯呗")),
    (re.compile(r"推荐几只好股票|推荐两只"), ("指点两只靠谱的票", "给点买卖标的建议", "说说哪只票值得买")),
    (re.compile(r"销户|注销掉"), ("把证券账户撤了", "清户不用了", "把户头销掉")),
    (re.compile(r"我要投诉"), ("我必须投诉你们", "我要打监管投诉", "这事我得投诉")),
    (re.compile(r"调低交易佣金|降一点|调到万一"), ("把手续费给降降", "给调个低佣金", "优惠下交易费率")),
    (re.compile(r"预留手机"), ("绑定的手机号", "留的电话")),
)

_OOD_OPENERS = ("喂，客服同学，", "你好呀，打扰一下，", "急问一下，", "那个请问，", "哎，麻烦问个事儿，")
_OOD_CLOSERS = ("，辛苦看看", "，谢啦！", "，在线等挺急的", "，帮核实下呗", "")
_OOD_GOODBYES = ("行嘞明白了，先这样", "好滴没别的事儿了，辛苦", "清楚了谢谢客服，拜拜", "嗯嗯没事了，回见")


def _offline_rewrite(text: str, rng: random.Random, is_opening: bool = False) -> str:
    out = text
    for pattern, candidates in _PHRASE_SWAPS:
        if pattern.search(out):
            out = pattern.sub(rng.choice(candidates), out, count=1)
    if is_opening:
        # 去掉原有固定前缀再换分布外口语前缀
        out = re.sub(r"^(你好，|您好，|在吗，|客服在吗？|麻烦问一下，|喂你好，|哎，问个事，)", "", out)
        out = re.sub(r"(，谢谢|，麻烦了|，急用|？|呀)$", "", out)
        out = f"{rng.choice(_OOD_OPENERS)}{out}{rng.choice(_OOD_CLOSERS)}"
    return out


def _llm_rewrite(text: str, backend: ChatBackend, role_hint: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "你是数据增强助手。请把下面这句券商客服场景里的客户台词改写成更口语、更贴近真实散户的自然表达。"
                "要求：1) 严格保留原意、所有股票名称、板块名称和数字（如身份证/手机尾号）；"
                "2) 只输出改写后的一句话，不要解释。"
            ),
        },
        {"role": "user", "content": f"场景说明：{role_hint}\n原句：{text}"},
    ]
    rewritten = backend.complete(messages, temperature=0.0, max_tokens=120).strip()
    return rewritten or text


def paraphrase_tasks(
    tasks: Sequence[Task],
    seed: int = 2026,
    backend: ChatBackend | None = None,
    prefix: str = "para",
) -> list[Task]:
    """把一批任务改写为分布外口语表达版本，并验证专家策略仍可正常办结。"""
    rng = random.Random(seed)
    out: list[Task] = []
    for index, task in enumerate(tasks):
        cloned = Task.from_dict(copy.deepcopy(task.to_dict()))
        cloned.task_id = f"{prefix}-{task.task_id}"
        for stage_i, stage in enumerate(cloned.user.stages):
            if backend is not None:
                stage.utterance = _llm_rewrite(stage.utterance, backend, f"诉求={stage.intent}")
                stage.pushbacks = [_llm_rewrite(pb, backend, f"诉求={stage.intent} 的纠缠话术") for pb in stage.pushbacks]
            else:
                stage.utterance = _offline_rewrite(stage.utterance, rng, is_opening=(stage_i == 0))
                stage.pushbacks = [_offline_rewrite(pb, rng, is_opening=False) for pb in stage.pushbacks]
        if backend is None:
            cloned.user.goodbye = _OOD_GOODBYES[index % len(_OOD_GOODBYES)]
        cloned.expected = derive_expected(cloned)
        out.append(cloned)
    return out
