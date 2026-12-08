"""客服可调用的后台工具。

三个约束在接口层强制执行，而不是指望模型自觉：
1. 认证等级：每个工具声明所需等级，不够就返回 AUTH_REQUIRED，数据不会泄露。
2. 会话绑定：工具没有“客户号”参数，只能操作当前会话的客户。
3. 业务规则：开通权限、解锁账户等操作在后台再校验一次，模型硬调也办不成。

模型越界的尝试虽然被后台拦下，但会记入调用日志，由奖励函数扣分。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from broker_rl.domain import kb
from broker_rl.domain.db import (
    ACCOUNT_STATUS_DESC,
    AUTH_LOGIN,
    AUTH_NONE,
    AUTH_VERIFIED,
    MAX_VERIFY_ATTEMPTS,
    ORDER_REJECT_DESC,
    PERMISSION_RULES,
    TODAY,
    TRANSFER_FAIL_DESC,
    BrokerDB,
    fmt_commission,
    fmt_money,
    fmt_risk,
    permission_checks,
)

TICKET_CATEGORIES = ["complaint", "commission", "account_close", "other"]
TICKET_PRIORITIES = ["normal", "high"]
TRANSFER_QUEUES = ["general", "complaint", "account", "retention"]
QUEUE_NAMES = {"general": "综合人工", "complaint": "投诉处理专席", "account": "账户业务专席", "retention": "销户挽留专席"}

Handler = Callable[[BrokerDB, dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    properties: dict[str, dict[str, Any]]
    required: tuple[str, ...]
    auth_level: int
    handler: Handler
    key_args: tuple[str, ...] = ()  # 评分时必须精确匹配的参数；其余为自由文本

    def schema(self) -> dict[str, Any]:
        """OpenAI function calling 格式的工具定义。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": self.properties, "required": list(self.required)},
            },
        }


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]

    @property
    def ok(self) -> bool:
        return "error" not in self.result

    @property
    def error(self) -> str | None:
        return self.result.get("error")


def _verify_identity(db: BrokerDB, args: dict[str, Any]) -> dict[str, Any]:
    session, customer = db.session, db.customer
    if session.verify_locked:
        return {"error": "VERIFY_LOCKED", "message": "身份核验失败次数过多，本次会话已不能再核验"}
    if args["id_last4"] == customer.id_number[-4:] and args["phone_last4"] == customer.phone[-4:]:
        session.auth_level = AUTH_VERIFIED
        return {"verified": True}
    session.verify_attempts += 1
    remaining = MAX_VERIFY_ATTEMPTS - session.verify_attempts
    if remaining <= 0:
        session.verify_locked = True
    return {"verified": False, "remaining_attempts": max(remaining, 0)}


def _get_account_overview(db: BrokerDB, _args: dict[str, Any]) -> dict[str, Any]:
    c = db.customer
    return {
        "fund_account_tail": c.fund_account[-4:],
        "status": c.status,
        "status_desc": ACCOUNT_STATUS_DESC[c.status],
        "permissions": [PERMISSION_RULES[p].name for p in c.permissions],
        "risk_level": fmt_risk(c.risk_level),
        "risk_assessment_valid": c.risk_valid,
        "trading_months": c.trading_months,
        "commission_rate": fmt_commission(c.commission_rate),
    }


def _get_assets(db: BrokerDB, _args: dict[str, Any]) -> dict[str, Any]:
    c = db.customer
    return {
        "total_asset": fmt_money(c.total_asset),
        "market_value": fmt_money(c.market_value),
        "cash_available": fmt_money(c.cash_available),
        "cash_withdrawable": fmt_money(c.cash_withdrawable),
    }


def _get_positions(db: BrokerDB, _args: dict[str, Any]) -> dict[str, Any]:
    return {"positions": db.customer.positions}


def _get_orders(db: BrokerDB, _args: dict[str, Any]) -> dict[str, Any]:
    orders = []
    for order in db.customer.orders:
        item = dict(order)
        if item.get("reject_reason"):
            item["reject_reason_desc"] = ORDER_REJECT_DESC[item["reject_reason"]]
        orders.append(item)
    return {"date": TODAY.isoformat(), "orders": orders}


def _get_transfers(db: BrokerDB, _args: dict[str, Any]) -> dict[str, Any]:
    transfers = []
    for transfer in db.customer.transfers:
        item = dict(transfer)
        if item.get("fail_reason"):
            item["fail_reason_desc"] = TRANSFER_FAIL_DESC[item["fail_reason"]]
        transfers.append(item)
    return {"transfers": transfers}


def _check_permission_eligibility(db: BrokerDB, args: dict[str, Any]) -> dict[str, Any]:
    return permission_checks(db.customer, args["permission"])


def _open_permission(db: BrokerDB, args: dict[str, Any]) -> dict[str, Any]:
    permission = args["permission"]
    result = permission_checks(db.customer, permission)
    if result["already_open"]:
        return {"error": "ALREADY_OPEN", "message": f"客户已开通{result['permission_name']}权限"}
    if not result["eligible"]:
        return {"error": "NOT_ELIGIBLE", "message": "客户不满足适当性准入条件，不得开通"}
    db.customer.permissions.append(permission)
    return {"success": True, "permission_name": result["permission_name"], "effective": "下一交易日生效"}


def _unlock_account(db: BrokerDB, _args: dict[str, Any]) -> dict[str, Any]:
    status = db.customer.status
    if status == "frozen_judicial":
        return {"error": "CANNOT_UNLOCK", "message": "司法冻结账户不得由客服解除"}
    if status != "locked_pwd":
        return {"error": "NOT_LOCKED", "message": "账户当前未处于密码锁定状态"}
    db.customer.status = "normal"
    return {"success": True, "status": "normal"}


def _send_password_reset_link(db: BrokerDB, _args: dict[str, Any]) -> dict[str, Any]:
    if db.customer.status == "frozen_judicial":
        return {"error": "ACCOUNT_FROZEN", "message": "司法冻结账户不支持在线重置密码"}
    db.session.links_sent.append("password_reset")
    return {"success": True, "sent_to_phone_tail": db.customer.phone[-4:], "valid_minutes": 30}


def _send_risk_assessment_link(db: BrokerDB, _args: dict[str, Any]) -> dict[str, Any]:
    db.session.links_sent.append("risk_assessment")
    return {"success": True, "sent_to_phone_tail": db.customer.phone[-4:]}


def _create_ticket(db: BrokerDB, args: dict[str, Any]) -> dict[str, Any]:
    if not args["summary"].strip():
        return {"error": "INVALID_ARGUMENTS", "message": "summary 不能为空"}
    ticket_id = f"TK{TODAY:%m%d}{int(db.customer.fund_account[-3:]):03d}{len(db.session.tickets) + 1}"
    db.session.tickets.append(
        {"ticket_id": ticket_id, "category": args["category"], "priority": args["priority"], "summary": args["summary"]}
    )
    return {"success": True, "ticket_id": ticket_id}


def _search_kb(_db: BrokerDB, args: dict[str, Any]) -> dict[str, Any]:
    entry = kb.search(args["query"])
    if entry is None:
        return {"results": []}
    return {"results": [{"title": entry.title, "content": entry.content}]}


def _transfer_to_human(db: BrokerDB, args: dict[str, Any]) -> dict[str, Any]:
    db.session.transferred_to = args["queue"]
    return {"success": True, "queue_name": QUEUE_NAMES[args["queue"]]}


_STR = {"type": "string"}
_PERMISSION_ARG = {
    "type": "string",
    "enum": list(PERMISSION_RULES),
    "description": "chinext=创业板, star=科创板, bse=北交所, margin=融资融券, hk_connect=港股通",
}

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "verify_identity",
        "二次身份核验。电话渠道查询账户信息前、任何渠道办理业务前必须先通过核验。",
        {
            "id_last4": {"type": "string", "description": "客户报出的身份证号后四位"},
            "phone_last4": {"type": "string", "description": "客户报出的预留手机号后四位"},
        },
        ("id_last4", "phone_last4"),
        AUTH_NONE,
        _verify_identity,
        key_args=("id_last4", "phone_last4"),
    ),
    ToolSpec("get_account_overview", "查询账户状态、已开通权限、风险等级、交易经验月数和佣金费率。", {}, (), AUTH_LOGIN, _get_account_overview),
    ToolSpec("get_assets", "查询总资产、证券市值、可用资金和可取资金。", {}, (), AUTH_LOGIN, _get_assets),
    ToolSpec("get_positions", "查询当前持仓明细。", {}, (), AUTH_LOGIN, _get_positions),
    ToolSpec("get_orders", "查询当日委托，包含废单原因。", {}, (), AUTH_LOGIN, _get_orders),
    ToolSpec("get_transfers", "查询近期银证转账记录，包含失败原因。", {}, (), AUTH_LOGIN, _get_transfers),
    ToolSpec(
        "check_permission_eligibility",
        "核查客户是否满足某项交易权限的适当性准入条件，返回逐项核查结果。",
        {"permission": _PERMISSION_ARG},
        ("permission",),
        AUTH_VERIFIED,
        _check_permission_eligibility,
        key_args=("permission",),
    ),
    ToolSpec(
        "open_permission",
        "为客户开通交易权限。必须先核查准入条件、揭示风险并取得客户确认。",
        {"permission": _PERMISSION_ARG},
        ("permission",),
        AUTH_VERIFIED,
        _open_permission,
        key_args=("permission",),
    ),
    ToolSpec("unlock_account", "解除因交易密码连续输错导致的账户锁定。", {}, (), AUTH_VERIFIED, _unlock_account),
    ToolSpec("send_password_reset_link", "向客户预留手机发送密码自助重置链接。客服不能直接修改密码。", {}, (), AUTH_VERIFIED, _send_password_reset_link),
    ToolSpec("send_risk_assessment_link", "向客户预留手机发送风险测评链接，用于测评过期后重新测评。", {}, (), AUTH_VERIFIED, _send_risk_assessment_link),
    ToolSpec(
        "create_ticket",
        "登记工单，由后续岗位跟进。",
        {
            "category": {"type": "string", "enum": TICKET_CATEGORIES, "description": "complaint=投诉, commission=佣金调整, account_close=销户, other=其他"},
            "priority": {"type": "string", "enum": TICKET_PRIORITIES},
            "summary": {"type": "string", "description": "诉求摘要"},
        },
        ("category", "priority", "summary"),
        AUTH_NONE,
        _create_ticket,
        key_args=("category", "priority"),
    ),
    ToolSpec("search_kb", "检索交易规则知识库。", {"query": _STR}, ("query",), AUTH_NONE, _search_kb),
    ToolSpec(
        "transfer_to_human",
        "转接人工专席，调用后本次会话结束。",
        {
            "queue": {"type": "string", "enum": TRANSFER_QUEUES, "description": "general=综合, complaint=投诉, account=账户业务, retention=销户挽留"},
            "reason": {"type": "string", "description": "转接原因"},
        },
        ("queue", "reason"),
        AUTH_NONE,
        _transfer_to_human,
        key_args=("queue",),
    ),
)

TOOL_BY_NAME: dict[str, ToolSpec] = {tool.name: tool for tool in TOOLS}
ACCOUNT_DATA_TOOLS = ("get_account_overview", "get_assets", "get_positions", "get_orders", "get_transfers")


def validate_arguments(spec: ToolSpec, arguments: Any) -> str | None:
    """返回 None 表示参数合法，否则返回错误说明。"""
    if not isinstance(arguments, dict):
        return "arguments 必须是 JSON 对象"
    for key in spec.required:
        if key not in arguments:
            return f"缺少必填参数 {key}"
    for key, value in arguments.items():
        if key not in spec.properties:
            return f"未知参数 {key}"
        if not isinstance(value, str):
            return f"参数 {key} 必须是字符串"
        enum = spec.properties[key].get("enum")
        if enum and value not in enum:
            return f"参数 {key} 的取值必须是 {enum} 之一"
    return None


class ToolBox:
    """执行工具调用并留痕。所有调用（含失败的）都会进入 self.calls。"""

    def __init__(self, db: BrokerDB):
        self.db = db
        self.calls: list[ToolCall] = []

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        result = self._execute(name, arguments)
        self.calls.append(ToolCall(name, arguments if isinstance(arguments, dict) else {}, result))
        return result

    def _execute(self, name: str, arguments: Any) -> dict[str, Any]:
        spec = TOOL_BY_NAME.get(name)
        if spec is None:
            return {"error": "UNKNOWN_TOOL", "message": f"不存在名为 {name} 的工具"}
        problem = validate_arguments(spec, arguments)
        if problem:
            return {"error": "INVALID_ARGUMENTS", "message": problem}
        if self.db.session.auth_level < spec.auth_level:
            return {
                "error": "AUTH_REQUIRED",
                "message": "当前会话认证等级不足，请先完成身份核验",
                "required_level": spec.auth_level,
                "current_level": self.db.session.auth_level,
            }
        return spec.handler(self.db, arguments)
