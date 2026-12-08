"""微型模型的抄写预训练：出题逻辑。不涉及模型训练，属于快速测试。"""

import json
import random
import re

from broker_rl.train.tiny import collect_keys, make_copy_drill, make_synthetic_drill

DIGITS = re.compile(r"\d+")

SESSION = [
    {"role": "user", "content": "帮我查一下可用资金"},
    {"role": "assistant", "content": '<tool_call>\n{"name": "get_assets", "arguments": {}}\n</tool_call>'},
    {"role": "user", "content": '<tool_response>\n{"cash_available": "34059.93", "cash_withdrawable": "2059.93"}\n</tool_response>'},
    {"role": "assistant", "content": "您当前可用资金为34059.93元，可取资金为2059.93元。客户经理将在3个工作日内联系您。"},
]


def _context_runs(drill):
    return {run for message in drill[:-1] if message["role"] != "assistant" for run in DIGITS.findall(message["content"])}


def test_copy_drill_ends_with_the_reply_and_starts_on_the_customer_side():
    drill = make_copy_drill(SESSION, random.Random(0))
    assert drill is not None
    assert drill[0]["role"] == "user"
    assert drill[-1]["role"] == "assistant"
    assert "可用资金为" in drill[-1]["content"]


def test_copied_numbers_are_replaced_consistently_on_both_sides():
    for seed in range(20):
        drill = make_copy_drill(SESSION, random.Random(seed))
        reply_runs = DIGITS.findall(drill[-1]["content"])
        # 回复里除了常数 3 以外的数字，都必须能在片段的上文里找到：换了数也还是“抄”
        assert set(reply_runs) - {"3"} <= _context_runs(drill), seed
        # 同一个数字串在两处出现时换成同一个值：.93 在两个金额里是同一个数字串
        amounts = re.findall(r"\d+\.(\d+)", drill[-1]["content"])
        assert len(set(amounts)) == 1, seed


def test_numbers_that_are_not_copied_are_left_alone():
    for seed in range(20):
        drill = make_copy_drill(SESSION, random.Random(seed))
        assert "3个工作日" in drill[-1]["content"], seed  # 上文里没有单独的 3，这是规程里的常数


def test_copy_drill_does_not_mutate_the_session():
    before = json.dumps(SESSION, ensure_ascii=False)
    make_copy_drill(SESSION, random.Random(1))
    assert json.dumps(SESSION, ensure_ascii=False) == before


def test_session_without_copying_yields_no_drill():
    session = [
        {"role": "user", "content": "给我推荐几只好股票吧"},
        {"role": "assistant", "content": "很抱歉，在线客服不能推荐具体证券。"},
    ]
    assert make_copy_drill(session, random.Random(0)) is None


def test_collect_keys_finds_json_field_names():
    assert collect_keys([SESSION]) == ["arguments", "cash_available", "cash_withdrawable", "name"]


def test_easiest_synthetic_drill_is_a_plain_echo():
    keys = collect_keys([SESSION])
    for seed in range(20):
        user, assistant = make_synthetic_drill(keys, random.Random(seed), difficulty=0.0)
        assert user["content"] == assistant["content"], seed


def test_hardest_synthetic_drill_asks_for_values_by_field_name():
    keys = [f"field_{index}" for index in range(10)]
    multi_field = 0
    for seed in range(50):
        user, assistant = make_synthetic_drill(keys, random.Random(seed), difficulty=1.0)
        multi_field += user["content"].count("field_") > 1
        if assistant["content"].startswith("{"):  # 客户发言 -> 工具参数 方向
            answer = json.loads(assistant["content"])
            assert answer, seed
            for key, value in answer.items():
                assert f"{key}是{value}" in user["content"], seed
        else:  # 工具结果 -> 回复 方向
            record = json.loads(user["content"])
            for part in assistant["content"].split("，"):
                key, value = part.split("为")
                assert record[key] == value, seed
    assert multi_field > 25  # 最高难度下，多数题目需要在多个字段里按名查找
