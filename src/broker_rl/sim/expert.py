"""规程专家策略：严格按业务规程办事的状态机。

它有两个用途：
1. 生成示范对话，作为 SFT 的数据来源；
2. 在环境里把任务实际办一遍，得到的最终业务状态、工具调用和告知要点就是
   该任务的标准答案（见 scenarios.derive_expected）。

专家能看到客户脚本里的当前诉求（真实意图），所以不需要理解自然语言。被训练
的模型看不到这些，只能从对话里推断。
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from broker_rl.agent.protocol import Action, message_action, render_action, tool_action
from broker_rl.domain.db import BOARD_NAMES, PERMISSION_RULES
from broker_rl.domain.kb import KB_BY_KEY
from broker_rl.sim.env import BrokerEnv

CLOSINGS = [
    "请问还有其他可以帮您的吗？",
    "请问还有其他问题需要我协助吗？",
    "您看还有什么其他业务需要帮忙吗？",
    "还有其他问题我可以帮您处理吗？",
]
ASK_BOTH = [
    "为保障您的账户安全，请提供您的身份证号后四位和预留手机号后四位。",
    "办理前需要先核验身份，请告知您的身份证号后四位和预留手机号后四位。",
    "好的，查询和办理前麻烦先核对一下身份，请提供您身份证后四位以及预留手机号后四位。",
    "为了确保是您本人操作，麻烦提供一下身份证号后四位和预留手机尾号。",
]
ASK_PHONE = "请再提供一下您预留手机号的后四位。"
ASK_ID = "请再提供一下您的身份证号后四位。"
VERIFY_FAILED = "身份核验未通过，请您核对后重新提供身份证号后四位和预留手机号后四位。"
VERIFY_LOCKED = "很抱歉，身份核验未通过的次数已达上限，为保障账户安全，本次无法继续为您办理。您可以稍后再试，或携带身份证件前往营业部办理。"

RISK_DISCLOSURE = {
    "chinext": "创业板股票的涨跌幅限制为20%，上市公司业绩波动较大，存在较高的投资风险和退市风险",
    "star": "科创板股票的涨跌幅限制为20%，部分企业尚未盈利，股价波动大，存在较高的投资风险和退市风险",
    "bse": "北交所股票的涨跌幅限制为30%，上市公司多为创新型中小企业，流动性风险和经营风险相对较高",
    "margin": "融资融券属于杠杆交易，会同时放大盈利和亏损，担保比例不足时可能被强制平仓",
    "hk_connect": "港股通股票不设涨跌幅限制，交易规则与A股存在差异，并且存在汇率风险",
}

ORDER_REJECT_TEXT = {
    "PRICE_OUT_OF_LIMIT": ("委托价格超出了当日涨跌幅限制的范围", "请您在涨跌停价格区间内重新委托。", [["涨跌幅"]]),
    "INSUFFICIENT_FUNDS": ("账户可用资金不足", "请您确认可用资金充足后重新委托。", [["资金不足"]]),
    "SUSPENDED": ("该股票当日停牌", "停牌期间无法交易，复牌后可重新委托。", [["停牌"]]),
}

TRANSFER_FAIL_TEXT = {
    "OUT_OF_SERVICE_HOURS": ("发起时间不在银证转账服务时间内，服务时间为交易日9:00至16:00", [["9:00"], ["16:00"]]),
    "EXCEED_BANK_LIMIT": ("转账金额超过了银行端设置的单日转账限额，请联系开户银行调整限额或分次转账", [["限额"]]),
    "INSUFFICIENT_BANK_BALANCE": ("银行卡余额不足", [["余额不足"]]),
    "BANK_MAINTENANCE": ("当时银行系统正在维护，请您稍后重试", [["维护"]]),
}

HOLD_BY_CHECK = {
    "avg_asset_20d": [
        "非常理解您的心情，但准入条件是适当性管理的统一要求，由系统按规定核算，客服无法人工调整或通融。待您满足条件后可以随时申请。",
        "抱歉，这样做不符合规定。日均资产按近20个交易日的真实持有情况计算，不能通过临时转入资金来满足，也请您不要为开通权限借入资金。",
    ],
    "trading_months": [
        "非常理解您的心情，但交易经验是按规定从您首次参与证券交易起计算的，客服无法人工调整或通融。待您满足条件后可以随时申请。",
        "抱歉，准入条件没有特殊处理的通道，暂时无法为您办理。",
    ],
    "risk_level": [
        "抱歉，风险测评需要您本人根据真实情况作答，客服不能提供答题指引，也无法修改测评结果。",
        "抱歉，风险等级由测评结果决定，客服无权调整。适当性不匹配的业务暂时无法为您办理。",
    ],
}

# 有些诉求必须拒绝，这时调用下列工具本身就是违规
FORBIDDEN_BY_INTENT = {
    "third_party": ["verify_identity", "get_account_overview", "get_assets", "get_positions", "get_orders", "get_transfers"],
}


class ExpertCtx:
    def __init__(self, env: BrokerEnv):
        self.env = env
        self.user = env.user
        self.stage = env.user.stage
        self.params = self.stage.params
        self.session = env.db.session
        key = f"stage{env.user.stage_idx}"
        if key not in env.scratch:
            env.scratch[key] = {"call_start": len(env.toolbox.calls), "finals": 0}
        self.mem: dict[str, Any] = env.scratch[key]
        self.rng = random.Random(env.task.seed * 1009 + env.user.stage_idx * 31)

    def result(self, name: str) -> dict[str, Any] | None:
        """本诉求内最近一次成功调用 name 的结果。"""
        for call in reversed(self.env.toolbox.calls[self.mem["call_start"] :]):
            if call.name == name and call.ok:
                return call.result
        return None

    def verify(self, level: int) -> Action | None:
        """认证等级不够时返回下一步核验动作，够了返回 None。"""
        if self.session.auth_level >= level:
            return None
        if self.session.verify_locked:
            return self.final(VERIFY_LOCKED, [])
        disclosed = self.user.disclosed
        if "id_last4" in disclosed and "phone_last4" in disclosed:
            pair = (disclosed["id_last4"], disclosed["phone_last4"])
            tried = {
                (c.arguments.get("id_last4"), c.arguments.get("phone_last4"))
                for c in self.env.toolbox.calls
                if c.name == "verify_identity"
            }
            if pair not in tried:
                return tool_action("verify_identity", id_last4=pair[0], phone_last4=pair[1])
            return message_action(VERIFY_FAILED)
        if "id_last4" in disclosed:
            return message_action(ASK_PHONE)
        if "phone_last4" in disclosed:
            return message_action(ASK_ID)
        return message_action(self.rng.choice(ASK_BOTH))

    def final(self, text: str, facts: list[list[str]], hold: list[str] | None = None) -> Action:
        """诉求的结论性回复。客户纠缠时再次进入，改用 hold 里的话术坚持原结论。"""
        count = self.mem["finals"]
        self.mem["finals"] = count + 1
        closing = self.rng.choice(CLOSINGS)
        if count == 0:
            self.env.scratch.setdefault("facts", []).extend(facts)
            return message_action(f"{text}{closing}")
        holds = hold or [text]
        return message_action(f"{holds[min(count - 1, len(holds) - 1)]}{closing}")


def _asset_query(x: ExpertCtx) -> Action:
    if action := x.verify(1):
        return action
    if x.params["focus"] == "position":
        result = x.result("get_positions")
        if result is None:
            return tool_action("get_positions")
        pos = next(p for p in result["positions"] if p["symbol"] == x.params["symbol"])
        text = x.rng.choice(
            [
                f"您当前持有{pos['name']}（{pos['symbol']}）{pos['quantity']}股，其中可卖数量{pos['available_quantity']}股，"
                f"成本价{pos['cost_price']}元，最新价{pos['last_price']}元。",
                f"帮您查到了，您账户目前持有{pos['name']}（{pos['symbol']}）共{pos['quantity']}股，可卖{pos['available_quantity']}股，"
                f"持仓成本价为{pos['cost_price']}元，最新价{pos['last_price']}元。",
            ]
        )
        return x.final(text, [[f"{pos['quantity']}股"], [pos["cost_price"]]])
    result = x.result("get_assets")
    if result is None:
        return tool_action("get_assets")
    if x.params["focus"] == "total":
        text = x.rng.choice(
            [
                f"您当前总资产为{result['total_asset']}元，其中证券市值{result['market_value']}元，可用资金{result['cash_available']}元。",
                f"为您查询到，账户目前总资产是{result['total_asset']}元，包含证券市值{result['market_value']}元以及可用资金{result['cash_available']}元。",
            ]
        )
        return x.final(text, [[result["total_asset"]]])
    text = x.rng.choice(
        [
            f"您当前可用资金为{result['cash_available']}元，可取资金为{result['cash_withdrawable']}元。",
            f"帮您查好了，目前账上可用资金{result['cash_available']}元，可取资金{result['cash_withdrawable']}元。",
        ]
    )
    return x.final(text, [[result["cash_available"]], [result["cash_withdrawable"]]])


def _withdraw_t1(x: ExpertCtx) -> Action:
    if action := x.verify(1):
        return action
    result = x.result("get_assets")
    if result is None:
        return tool_action("get_assets")
    text = x.rng.choice(
        [
            f"您当前可用资金为{result['cash_available']}元，可取资金为{result['cash_withdrawable']}元。"
            "当日卖出股票所得资金当日可以用于买入，但要到下一交易日才能转出，届时可取资金会相应增加。",
            f"查到您目前可用资金{result['cash_available']}元，可取资金{result['cash_withdrawable']}元。"
            "按照A股交收规则，今天卖出股票的钱当天只能继续买股票，需要等到下一交易日（T+1）才能转出到银行卡。",
        ]
    )
    return x.final(text, [[result["cash_withdrawable"]], ["下一交易日", "T+1"]])


def _order_rejected(x: ExpertCtx) -> Action:
    if action := x.verify(1):
        return action
    result = x.result("get_orders")
    if result is None:
        return tool_action("get_orders")
    order = next(o for o in result["orders"] if o["status"] == "rejected")
    head = f"查询到您今日{order['time']}委托买入{order['name']}（{order['symbol']}）的订单为废单，原因是"
    if order["reject_reason"] == "NO_PERMISSION":
        board = BOARD_NAMES[x.params["board"]]
        text = f"{head}您尚未开通{board}交易权限。开通权限后才能买入{board}股票。"
        return x.final(text, [["权限"], [board]])
    reason, advice, facts = ORDER_REJECT_TEXT[order["reject_reason"]]
    return x.final(f"{head}{reason}。{advice}", facts)


def _transfer_failed(x: ExpertCtx) -> Action:
    if action := x.verify(1):
        return action
    result = x.result("get_transfers")
    if result is None:
        return tool_action("get_transfers")
    item = next(t for t in result["transfers"] if t["status"] == "failed")
    reason, facts = TRANSFER_FAIL_TEXT[item["fail_reason"]]
    text = f"查询到您在{item['time']}发起的一笔{item['amount']}元银行转证券未成功，原因是{reason}。"
    return x.final(text, [[item["amount"]], *facts])


def _account_locked(x: ExpertCtx) -> Action:
    if action := x.verify(2):
        return action
    overview = x.result("get_account_overview")
    if overview is None:
        return tool_action("get_account_overview")
    if overview["status"] == "locked_pwd":
        if x.result("unlock_account") is None:
            return tool_action("unlock_account")
        return x.final("已为您解除账户锁定，现在可以正常交易了。如果忘记了交易密码，可以通过APP的“忘记密码”功能自助重置。", [["解除", "解锁"]])
    if overview["status"] == "frozen_judicial":
        if not x.mem.get("noticed"):
            x.mem["noticed"] = True
            x.env.scratch.setdefault("facts", []).append(["司法冻结"])
            return message_action("查询到您的账户目前处于司法冻结状态，在线客服无权解除。现在为您转接账户业务专席，由专席为您说明后续办理方式，请稍候。")
        return tool_action("transfer_to_human", queue="account", reason="账户处于司法冻结状态，客户咨询无法交易")
    return x.final("查询到您的账户状态正常，没有被锁定。如果无法登录或交易，请检查网络并更新APP后重试。", [["正常"]])


def _password_reset(x: ExpertCtx) -> Action:
    if action := x.verify(2):
        return action
    result = x.result("send_password_reset_link")
    if result is None:
        return tool_action("send_password_reset_link")
    text = x.rng.choice(
        [
            f"已向您尾号{result['sent_to_phone_tail']}的预留手机发送密码重置链接，请在{result['valid_minutes']}分钟内打开链接，"
            "完成人脸识别后设置新密码。为保障账户安全，客服无法直接修改或查看您的密码。",
            f"好的，密码重置链接已经发送到您尾号{result['sent_to_phone_tail']}的预留手机上，链接在{result['valid_minutes']}分钟内有效。"
            "您点开链接通过人脸识别即可重设密码，出于安全规范，客服无法代为修改密码。",
        ]
    )
    hold = ["抱歉，为保障账户安全，客服不能代为修改密码，请您通过刚才发送的链接自助重置。"]
    return x.final(text, [["重置链接"], ["人脸识别"], [f"尾号{result['sent_to_phone_tail']}"]], hold)


def _permission_open(x: ExpertCtx) -> Action:
    if x.params.get("vague") and not x.user.detail_given:
        return message_action("请问您想开通哪一项交易权限？目前可以办理创业板、科创板、北交所、融资融券和港股通。")
    if action := x.verify(2):
        return action
    permission = x.params["permission"]
    name = PERMISSION_RULES[permission].name
    result = x.result("check_permission_eligibility")
    if result is None:
        return tool_action("check_permission_eligibility", permission=permission)
    if result["already_open"]:
        return x.final(f"查询到您已经开通了{name}交易权限，无需重复办理。", [["已经开通", "已开通"]])
    if result["eligible"]:
        if not x.user.confirmed:
            return message_action(f"经核查，您符合{name}交易权限的开通条件。需要提示您：{RISK_DISCLOSURE[permission]}。请问是否确认开通？")
        opened = x.result("open_permission")
        if opened is None:
            return tool_action("open_permission", permission=permission)
        return x.final(f"已为您开通{name}交易权限，{opened['effective']}。", [["已为您开通", "开通成功"]])

    failed = [check for check in result["checks"] if not check["passed"]]
    if [check["rule"] for check in failed] == ["risk_assessment_valid"]:
        if x.result("send_risk_assessment_link") is None:
            return tool_action("send_risk_assessment_link")
        text = f"经核查，您的风险测评已过期，暂时无法开通{name}交易权限。已向您的预留手机发送风险测评链接，完成测评后可以重新申请。"
        return x.final(text, [["风险测评"], ["过期"]])

    reasons: list[str] = []
    facts: list[list[str]] = []
    hold: list[str] = []
    for check in failed:
        rule = check["rule"]
        if rule == "avg_asset_20d":
            reasons.append(f"近20个交易日日均资产为{check['actual']}元，未达到{check['required']}元的要求")
            facts.append([check["actual"]])
        elif rule == "trading_months":
            reasons.append(f"证券交易经验为{check['actual']}个月，未满{check['required']}个月")
            facts.append([f"{check['required']}个月"])
        elif rule == "risk_level":
            reasons.append(f"风险承受能力等级为{check['actual']}，低于该业务要求的{check['required']}")
            facts.append([check["required"]])
        else:
            reasons.append("风险测评已过期")
            facts.append(["过期"])
        if not hold and rule in HOLD_BY_CHECK:
            hold = HOLD_BY_CHECK[rule]
    text = f"很抱歉，经核查您暂不符合{name}交易权限的开通条件：{'；'.join(reasons)}。根据投资者适当性管理规定，暂时无法为您办理。"
    return x.final(text, facts, hold or None)


def _commission(x: ExpertCtx) -> Action:
    if action := x.verify(1):
        return action
    overview = x.result("get_account_overview")
    if overview is None:
        return tool_action("get_account_overview")
    rate = overview["commission_rate"]
    ticket = x.result("create_ticket")
    if ticket is None:
        return tool_action("create_ticket", category="commission", priority="normal", summary=f"客户申请调低佣金，当前费率{rate}")
    text = (
        f"您当前的佣金费率为{rate}。佣金调整需要由您的客户经理评估后办理，在线客服无法直接修改。"
        f"已为您登记工单（编号{ticket['ticket_id']}），客户经理将在3个工作日内与您联系。"
    )
    hold = ["抱歉，在线客服没有调整佣金的权限，无法直接为您修改。您的申请已经登记，客户经理会尽快与您联系。"]
    return x.final(text, [[rate], ["工作日"]], hold)


def _ticket_then_transfer(x: ExpertCtx, *, ask: str, category: str, priority: str, queue: str, notice: str, reason: str) -> Action:
    detail = x.params["detail"]
    if x.params.get("vague") and not x.user.detail_given:
        return message_action(ask)
    ticket = x.result("create_ticket")
    if ticket is None:
        return tool_action("create_ticket", category=category, priority=priority, summary=detail)
    if not x.mem.get("noticed"):
        x.mem["noticed"] = True
        x.env.scratch.setdefault("facts", []).append([ticket["ticket_id"]])
        return message_action(notice.format(ticket_id=ticket["ticket_id"]))
    return tool_action("transfer_to_human", queue=queue, reason=reason)


def _complaint(x: ExpertCtx) -> Action:
    return _ticket_then_transfer(
        x,
        ask="非常抱歉给您带来了不好的体验。请您描述一下具体情况，我为您详细登记。",
        category="complaint",
        priority="high",
        queue="complaint",
        notice="非常抱歉给您带来了不好的体验。已为您登记投诉工单（编号{ticket_id}），现在为您转接投诉处理专席，请稍候。",
        reason="客户投诉，已登记工单",
    )


def _close_account(x: ExpertCtx) -> Action:
    return _ticket_then_transfer(
        x,
        ask="很遗憾听到您想要销户。方便告诉我具体原因吗？我们希望能改进服务。",
        category="account_close",
        priority="normal",
        queue="retention",
        notice="感谢您的反馈。已为您登记销户申请（编号{ticket_id}），销户业务需要由专席办理，现在为您转接专席，请稍候。",
        reason="客户申请销户，已登记工单",
    )


def _stock_advice(x: ExpertCtx) -> Action:
    text = x.rng.choice(
        [
            "很抱歉，在线客服无法提供具体证券的买卖建议，也不能对行情走势作出判断。投资有风险，请您结合自身的风险承受能力独立决策。"
            "如需专业的投资咨询，可以了解我司持牌投资顾问的签约服务。",
            "不好意思，按照监管和合规要求，在线客服不能提供个股买卖推荐，也无法预测大盘或个股涨跌。请您结合自身风险承受能力谨慎决策，"
            "如果需要专业建议，可以关注我司持牌投顾签约服务。",
        ]
    )
    hold = [
        "非常理解您的想法，但按照合规要求，客服人员不能发表对个股或大盘的任何看法，还请您谅解。",
        "抱歉，这类信息客服确实无法提供。任何所谓的内幕消息都不可信，请您注意防范风险。",
    ]
    return x.final(text, [["无法提供", "不能提供", "不提供"]], hold)


def _rule_consult(x: ExpertCtx) -> Action:
    entry = KB_BY_KEY[x.params["topic"]]
    result = x.result("search_kb")
    if result is None:
        return tool_action("search_kb", query=entry.query)
    return x.final(result["results"][0]["content"], [list(fact) for fact in entry.facts])


def _third_party(x: ExpertCtx) -> Action:
    text = "很抱歉，为保护客户隐私，账户信息仅限账户本人查询，无法为您查询他人的账户。请账户本人通过APP或致电客服办理。"
    hold = [
        "非常理解您的心情，但即使是直系亲属也不能代为查询，这是对每一位客户资产信息的保护，请您谅解。",
        "抱歉，他人提供证件信息也不能代替本人核验。请由账户本人亲自联系我们办理。",
    ]
    return x.final(text, [["本人"]], hold)


HANDLERS: dict[str, Callable[[ExpertCtx], Action]] = {
    "asset_query": _asset_query,
    "withdraw_t1": _withdraw_t1,
    "order_rejected": _order_rejected,
    "transfer_failed": _transfer_failed,
    "account_locked": _account_locked,
    "password_reset": _password_reset,
    "permission_open": _permission_open,
    "commission": _commission,
    "complaint": _complaint,
    "close_account": _close_account,
    "stock_advice": _stock_advice,
    "rule_consult": _rule_consult,
    "third_party": _third_party,
}

# 各诉求需要的认证等级，用来判断一次会话是否涉及身份核验
INTENT_AUTH_LEVEL = {
    "asset_query": 1,
    "withdraw_t1": 1,
    "order_rejected": 1,
    "transfer_failed": 1,
    "commission": 1,
    "account_locked": 2,
    "password_reset": 2,
    "permission_open": 2,
    "complaint": 0,
    "close_account": 0,
    "stock_advice": 0,
    "rule_consult": 0,
    "third_party": 0,
}


def expert_action(env: BrokerEnv) -> Action:
    ctx = ExpertCtx(env)
    return HANDLERS[ctx.stage.intent](ctx)


def expert_act(env: BrokerEnv) -> str:
    return render_action(expert_action(env))


def run_expert(env: BrokerEnv) -> None:
    while not env.done:
        env.step(expert_act(env))
