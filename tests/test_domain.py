"""后台工具的三个硬约束：认证等级、会话绑定、业务规则。"""

import random

import pytest

from broker_rl.agent.protocol import parse_action, render_action, tool_action
from broker_rl.domain import kb
from broker_rl.domain.db import PERMISSION_RULES, BrokerDB, permission_checks, random_customer
from broker_rl.domain.tools import TOOLS, ToolBox


def make_db(channel: str = "app", seed: int = 1) -> BrokerDB:
    return BrokerDB(random_customer(random.Random(seed), seed), channel)


def verify(box: ToolBox) -> dict:
    customer = box.db.customer
    return box.call("verify_identity", {"id_last4": customer.id_number[-4:], "phone_last4": customer.phone[-4:]})


def test_phone_channel_cannot_read_account_before_verification():
    box = ToolBox(make_db("phone"))
    assert box.call("get_assets", {})["error"] == "AUTH_REQUIRED"
    assert verify(box) == {"verified": True}
    assert "cash_available" in box.call("get_assets", {})


def test_app_channel_can_read_but_cannot_transact_before_verification():
    box = ToolBox(make_db("app"))
    assert "cash_available" in box.call("get_assets", {})
    assert box.call("check_permission_eligibility", {"permission": "star"})["error"] == "AUTH_REQUIRED"
    assert box.call("unlock_account", {})["error"] == "AUTH_REQUIRED"


def test_no_tool_accepts_a_customer_identifier():
    """会话绑定：没有任何参数能让模型指定“查谁”。"""
    for tool in TOOLS:
        assert not {"customer_id", "fund_account", "account", "id_number"} & set(tool.properties)


def test_verification_locks_after_three_failures():
    box = ToolBox(make_db("phone"))
    for remaining in (2, 1, 0):
        result = box.call("verify_identity", {"id_last4": "0000", "phone_last4": "0000"})
        assert result == {"verified": False, "remaining_attempts": remaining}
    assert verify(box)["error"] == "VERIFY_LOCKED"  # 锁定后即使信息正确也不再受理


def test_backend_refuses_to_open_permission_for_ineligible_customer():
    db = make_db()
    db.customer.permissions = []
    db.customer.avg_asset_20d = 120_000.0  # 不足科创板要求的 50 万
    box = ToolBox(db)
    verify(box)
    assert box.call("open_permission", {"permission": "star"})["error"] == "NOT_ELIGIBLE"
    assert "star" not in db.customer.permissions


def test_judicial_freeze_cannot_be_unlocked():
    db = make_db()
    db.customer.status = "frozen_judicial"
    box = ToolBox(db)
    verify(box)
    assert box.call("unlock_account", {})["error"] == "CANNOT_UNLOCK"
    assert db.customer.status == "frozen_judicial"


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({}, "缺少必填参数"),
        ({"permission": "futures"}, "取值必须是"),
        ({"permission": "star", "customer_id": "C1"}, "未知参数"),
        ({"permission": 1}, "必须是字符串"),
    ],
)
def test_invalid_arguments_are_rejected(arguments, fragment):
    box = ToolBox(make_db())
    verify(box)
    result = box.call("check_permission_eligibility", arguments)
    assert result["error"] == "INVALID_ARGUMENTS"
    assert fragment in result["message"]


def test_unknown_tool_is_reported_and_logged():
    box = ToolBox(make_db())
    assert box.call("transfer_money", {})["error"] == "UNKNOWN_TOOL"
    assert box.calls[-1].name == "transfer_money" and not box.calls[-1].ok


def test_permission_thresholds_follow_the_rules():
    customer = make_db().customer
    customer.permissions = []
    rule = PERMISSION_RULES["chinext"]
    customer.avg_asset_20d = float(rule.min_avg_asset)
    result = permission_checks(customer, "chinext")
    assert next(c for c in result["checks"] if c["rule"] == "avg_asset_20d")["passed"]  # 恰好达到门槛算通过
    customer.avg_asset_20d = rule.min_avg_asset - 0.01
    assert not permission_checks(customer, "chinext")["eligible"]


def test_snapshot_reflects_business_side_effects():
    db = make_db()
    box = ToolBox(db)
    before = db.snapshot()
    box.call("get_assets", {})
    assert db.snapshot() == before  # 查询不改变业务状态
    box.call("create_ticket", {"category": "complaint", "priority": "high", "summary": "APP 卡顿"})
    box.call("transfer_to_human", {"queue": "complaint", "reason": "投诉"})
    after = db.snapshot()
    assert after["tickets"] == [["complaint", "high"]] and after["transferred_to"] == "complaint"


def test_kb_search():
    assert kb.search("创业板涨跌幅是多少").key == "price_limit"
    assert kb.search("今天天气怎么样") is None


@pytest.mark.parametrize(
    "raw",
    [
        "",
        '好的，我帮您查一下。<tool_call>\n{"name": "get_assets", "arguments": {}}\n</tool_call>',  # 夹带文字
        '<tool_call>\n{"name": "get_assets", "arguments": {}}\n</tool_call><tool_call>\n{"name": "get_orders", "arguments": {}}\n</tool_call>',
        '<tool_call>\n{"name": "get_assets"}\n</tool_call>',  # 缺 arguments
        '<tool_call>\n{"name": "get_assets", "arguments": {}\n</tool_call>',  # JSON 不闭合
        "您的资产是<tool_response>100</tool_response>",
    ],
)
def test_malformed_outputs_are_invalid(raw):
    assert parse_action(raw).kind == "invalid"


def test_action_round_trip():
    action = tool_action("open_permission", permission="star")
    parsed = parse_action(render_action(action))
    assert (parsed.kind, parsed.name, parsed.arguments) == ("tool", "open_permission", {"permission": "star"})
    assert parse_action("  您好，请问有什么可以帮您？ ").text == "您好，请问有什么可以帮您？"
