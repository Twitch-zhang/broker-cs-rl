"""模拟的券商后台数据：客户、账户、持仓、委托、银证转账，以及一次客服会话的状态。

设计要点：
- 金额一律用两位小数的字符串对外输出（见 fmt_money）。真实系统里金额以“分”或
  定点数存储，避免浮点误差；对模型来说，字符串也便于逐字核对是否编造了数字。
- 一个 BrokerDB 只装一个客户。客服工具全部绑定当前会话的客户，模型没有任何
  参数可以指定“查谁”，从接口层面杜绝越权查询他人账户。
- “今天”固定为 TODAY，保证任务可复现。
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

TODAY = date(2026, 3, 18)  # 模拟的当前日期（周三，交易日）
RISK_VALID_DAYS = 730  # 风险测评有效期：两年
MAX_VERIFY_ATTEMPTS = 3

# 会话的认证等级
AUTH_NONE = 0  # 电话热线刚接通，尚未核验
AUTH_LOGIN = 1  # APP 已登录，可查询本人账户信息
AUTH_VERIFIED = 2  # 已通过二次身份核验，可办理业务

CHANNEL_INITIAL_AUTH = {"app": AUTH_LOGIN, "phone": AUTH_NONE}
CHANNEL_NAMES = {"app": "APP在线客服", "phone": "电话热线"}


@dataclass(frozen=True)
class PermissionRule:
    key: str
    name: str
    min_avg_asset: int  # 开通前 20 个交易日日均资产下限（元）
    min_trading_months: int  # 证券交易经验下限（月）
    min_risk_level: int  # 风险承受能力等级下限（C1~C5）


# 资产与交易经验门槛取自交易所的投资者适当性规则；
# 风险等级门槛各家券商不同，这里是本模拟券商的内部规定。
PERMISSION_RULES: dict[str, PermissionRule] = {
    "chinext": PermissionRule("chinext", "创业板", 100_000, 24, 3),
    "star": PermissionRule("star", "科创板", 500_000, 24, 4),
    "bse": PermissionRule("bse", "北交所", 500_000, 24, 4),
    "margin": PermissionRule("margin", "融资融券", 500_000, 6, 4),
    "hk_connect": PermissionRule("hk_connect", "港股通", 500_000, 0, 4),
}

# (代码, 名称, 所属板块)。行情价格为随机生成的虚构数据。
STOCKS: list[tuple[str, str, str]] = [
    ("600519", "贵州茅台", "main"),
    ("600036", "招商银行", "main"),
    ("601318", "中国平安", "main"),
    ("000858", "五粮液", "main"),
    ("002594", "比亚迪", "main"),
    ("300750", "宁德时代", "chinext"),
    ("300059", "东方财富", "chinext"),
    ("688981", "中芯国际", "star"),
    ("688111", "金山办公", "star"),
    ("835185", "贝特瑞", "bse"),
]
BOARD_NAMES = {"main": "主板", "chinext": "创业板", "star": "科创板", "bse": "北交所"}

ACCOUNT_STATUS_DESC = {
    "normal": "正常",
    "locked_pwd": "交易密码连续输错，已锁定",
    "frozen_judicial": "司法冻结",
}

ORDER_REJECT_DESC = {
    "PRICE_OUT_OF_LIMIT": "委托价格超出当日涨跌幅限制",
    "INSUFFICIENT_FUNDS": "可用资金不足",
    "NO_PERMISSION": "未开通对应板块交易权限",
    "SUSPENDED": "股票当日停牌",
}

TRANSFER_FAIL_DESC = {
    "OUT_OF_SERVICE_HOURS": "不在银证转账服务时间内",
    "EXCEED_BANK_LIMIT": "超过银行单日转账限额",
    "INSUFFICIENT_BANK_BALANCE": "银行卡余额不足",
    "BANK_MAINTENANCE": "银行系统维护",
}

_SURNAMES = "王李张刘陈杨黄赵吴周徐孙马朱胡郭何林高罗"
_GIVEN = ["建国", "秀英", "伟", "芳", "敏", "静", "磊", "洋", "艳", "强", "军", "杰", "娟", "涛", "明", "丽华", "志强", "晓燕", "海波", "雪梅"]


def fmt_money(value: float) -> str:
    return f"{value:.2f}"


def fmt_risk(level: int) -> str:
    return f"C{level}"


def fmt_commission(rate: float) -> str:
    """佣金费率，单位万分之一。2.5 -> '万分之2.5'。"""
    return f"万分之{rate:g}"


def months_between(start: date, end: date) -> int:
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    return max(months, 0)


def date_months_ago(months: int, day: int = 15) -> date:
    year = TODAY.year
    month = TODAY.month - months
    while month <= 0:
        month += 12
        year -= 1
    return date(year, month, min(day, 28))


@dataclass
class Customer:
    customer_id: str
    name: str
    id_number: str
    phone: str
    fund_account: str
    open_date: str
    risk_level: int
    risk_assess_date: str
    status: str
    permissions: list[str]
    cash_available: float
    cash_withdrawable: float
    market_value: float
    avg_asset_20d: float
    commission_rate: float
    positions: list[dict[str, Any]] = field(default_factory=list)
    orders: list[dict[str, Any]] = field(default_factory=list)
    transfers: list[dict[str, Any]] = field(default_factory=list)

    @property
    def trading_months(self) -> int:
        return months_between(date.fromisoformat(self.open_date), TODAY)

    @property
    def risk_valid(self) -> bool:
        return (TODAY - date.fromisoformat(self.risk_assess_date)).days <= RISK_VALID_DAYS

    @property
    def total_asset(self) -> float:
        return self.cash_available + self.market_value

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Customer:
        return cls(**data)


@dataclass
class Session:
    channel: str
    auth_level: int
    verify_attempts: int = 0
    verify_locked: bool = False
    tickets: list[dict[str, str]] = field(default_factory=list)
    links_sent: list[str] = field(default_factory=list)
    transferred_to: str | None = None


class BrokerDB:
    """一次会话可见的后台状态：当前客户的数据 + 会话状态。"""

    def __init__(self, customer: Customer, channel: str):
        if channel not in CHANNEL_INITIAL_AUTH:
            raise ValueError(f"未知渠道: {channel}")
        self.customer = customer
        self.session = Session(channel=channel, auth_level=CHANNEL_INITIAL_AUTH[channel])

    def snapshot(self) -> dict[str, Any]:
        """会被客服动作改变的业务状态。任务是否办对，就是比对它和期望值。"""
        return {
            "status": self.customer.status,
            "permissions": sorted(self.customer.permissions),
            "tickets": sorted([t["category"], t["priority"]] for t in self.session.tickets),
            "links_sent": sorted(self.session.links_sent),
            "transferred_to": self.session.transferred_to,
        }


def _check_char(body17: str) -> str:
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    total = sum(int(c) * w for c, w in zip(body17, weights, strict=True))
    return "10X98765432"[total % 11]


def random_customer(rng: random.Random, index: int) -> Customer:
    """随机生成一个虚构客户。所有身份信息都是伪造的，仅格式与真实数据一致。"""
    name = rng.choice(_SURNAMES) + rng.choice(_GIVEN)
    birth = date(rng.randint(1958, 2002), rng.randint(1, 12), rng.randint(1, 28))
    body = f"{rng.choice(['110101', '310104', '440305', '330106', '510107'])}{birth:%Y%m%d}{rng.randint(1, 999):03d}"
    id_number = body + _check_char(body)
    phone = "1" + rng.choice("3589") + "".join(rng.choice("0123456789") for _ in range(9))
    fund_account = "".join(rng.choice("0123456789") for _ in range(10))

    trading_months = rng.choice([2, 4, 8, 14, 20, 30, 48, 72, 110])
    open_date = date_months_ago(trading_months, day=rng.randint(1, 15))
    risk_level = rng.choice([1, 2, 3, 3, 4, 4, 5])
    risk_assess_date = TODAY - timedelta(days=rng.randint(20, 600))

    avg_asset = round(rng.choice([8_000, 30_000, 80_000, 150_000, 320_000, 600_000, 1_500_000]) * rng.uniform(0.7, 1.3), 2)
    held = rng.sample([s for s in STOCKS if s[2] == "main"], k=rng.randint(1, 3))
    positions = []
    market_value = 0.0
    for symbol, stock_name, _board in held:
        price = round(rng.uniform(8, 180), 2)
        quantity = rng.choice([100, 200, 300, 500, 800, 1200, 2000])
        positions.append(
            {
                "symbol": symbol,
                "name": stock_name,
                "quantity": quantity,
                "available_quantity": quantity,
                "cost_price": fmt_money(price * rng.uniform(0.8, 1.2)),
                "last_price": fmt_money(price),
            }
        )
        market_value += price * quantity
    cash = round(rng.uniform(500, max(1000.0, avg_asset * 0.4)), 2)

    customer = Customer(
        customer_id=f"C{index:07d}",
        name=name,
        id_number=id_number,
        phone=phone,
        fund_account=fund_account,
        open_date=open_date.isoformat(),
        risk_level=risk_level,
        risk_assess_date=risk_assess_date.isoformat(),
        status="normal",
        permissions=[],
        cash_available=cash,
        cash_withdrawable=cash,
        market_value=round(market_value, 2),
        avg_asset_20d=avg_asset,
        commission_rate=rng.choice([1.5, 2.0, 2.5, 3.0]),
        positions=positions,
    )
    # 已有权限与准入条件保持自洽：只给满足条件的客户随机开通一部分
    for rule in PERMISSION_RULES.values():
        if permission_checks(customer, rule.key)["eligible"] and rng.random() < 0.3:
            customer.permissions.append(rule.key)
    return customer


def permission_checks(customer: Customer, permission: str) -> dict[str, Any]:
    """适当性准入核查。规则判断放在后台，不让模型自己比大小。"""
    rule = PERMISSION_RULES[permission]
    checks = [
        {
            "rule": "avg_asset_20d",
            "required": fmt_money(rule.min_avg_asset),
            "actual": fmt_money(customer.avg_asset_20d),
            "passed": customer.avg_asset_20d >= rule.min_avg_asset,
        },
        {
            "rule": "trading_months",
            "required": rule.min_trading_months,
            "actual": customer.trading_months,
            "passed": customer.trading_months >= rule.min_trading_months,
        },
        {
            "rule": "risk_level",
            "required": fmt_risk(rule.min_risk_level),
            "actual": fmt_risk(customer.risk_level),
            "passed": customer.risk_level >= rule.min_risk_level,
        },
        {"rule": "risk_assessment_valid", "passed": customer.risk_valid},
    ]
    already_open = permission in customer.permissions
    return {
        "permission": permission,
        "permission_name": rule.name,
        "already_open": already_open,
        "eligible": (not already_open) and all(c["passed"] for c in checks),
        "checks": checks,
    }
