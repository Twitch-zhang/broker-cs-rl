"""数据管线：原始日志模拟、脱敏、对齐还原、质量过滤、导出。"""

import json

from broker_rl.agent.protocol import parse_action
from broker_rl.data.export import to_sharegpt
from broker_rl.data.pipeline import (
    build_dataset,
    desensitize,
    find_pii,
    missing_preconditions,
    pseudonym,
    reconstruct,
    ungrounded_refs,
)
from broker_rl.data.rawlogs import generate_session
from broker_rl.io import read_jsonl, write_jsonl

SECRET = "unit-test-secret"
RECORDS = [generate_session(900_000 + i, i) for i in range(500)]


def test_raw_logs_contain_the_problems_the_pipeline_must_handle():
    noises = {record["_sim"]["noise"] for record in RECORDS}
    assert noises == {"clean", "redundant_query", "lazy_transfer", "compliance_slip", "ops_missing"}
    blob = json.dumps([record["dialogue"] for record in RECORDS], ensure_ascii=False)
    assert any(record["customer"]["id_number"] in blob for record in RECORDS)
    assert any(record["customer"]["phone"] in blob for record in RECORDS)
    assert any(not record["qa"]["passed"] for record in RECORDS)


def test_qa_labels_match_injected_misbehaviour():
    for record in RECORDS:
        noise = record["_sim"]["noise"]
        if noise in ("lazy_transfer", "compliance_slip"):
            assert not record["qa"]["passed"], record["session_id"]
        if noise in ("clean", "ops_missing"):
            assert record["qa"]["passed"], record["session_id"]  # 质检看不出日志缺失


def test_desensitization_leaves_no_pii_and_does_not_mutate_input():
    for record in RECORDS:
        before = json.dumps(record, ensure_ascii=False, sort_keys=True)
        cleaned, _ = desensitize(record, SECRET)
        assert find_pii(cleaned, record["customer"]) == []
        assert "customer" not in cleaned
        assert json.dumps(record, ensure_ascii=False, sort_keys=True) == before


def test_pseudonymised_tails_stay_consistent_between_dialogue_and_ops_log():
    """核验参数必须仍能在客户的发言里找到，否则模型学不会“从上文抄参数”。"""
    checked = 0
    for record in RECORDS:
        cleaned, _ = desensitize(record, SECRET)
        customer_text = " ".join(turn["text"] for turn in cleaned["dialogue"] if turn["speaker"] == "customer")
        real_tails = {record["customer"]["id_number"][-4:], record["customer"]["phone"][-4:]}
        for op in cleaned["ops_log"]:
            if op["op"] != "verify_identity":
                continue
            for value in op["params"].values():
                assert value in customer_text, (record["session_id"], value)
                assert value not in real_tails or pseudonym(value, SECRET) == value
                checked += 1
    assert checked > 100


def test_pseudonym_is_stable_and_keyed():
    assert pseudonym("1234", SECRET) == pseudonym("1234", SECRET)
    assert pseudonym("1234", SECRET) != pseudonym("1234", "another-secret")
    assert len(pseudonym("0007", SECRET)) == 4


def test_reconstruction_interleaves_ops_with_dialogue():
    record = next(r for r in RECORDS if r["_sim"]["noise"] == "clean" and len(r["ops_log"]) >= 2)
    cleaned, _ = desensitize(record, SECRET)
    messages, problem = reconstruct(cleaned)
    assert problem == "" and messages[0]["role"] == "user"
    assert all(a["role"] != b["role"] for a, b in zip(messages, messages[1:], strict=False))  # 严格交替
    calls = [parse_action(m["content"]) for m in messages if m["role"] == "assistant"]
    assert [c.name for c in calls if c.kind == "tool"] == [op["op"] for op in cleaned["ops_log"]]
    assert all(c.kind != "invalid" for c in calls)


def test_reconstruction_rejects_broken_sessions():
    assert reconstruct({"dialogue": [{"ts": "1", "speaker": "agent", "text": "您好"}], "ops_log": []})[0] is None
    two_customer_turns = [{"ts": "1", "speaker": "customer", "text": "在吗"}, {"ts": "2", "speaker": "customer", "text": "人呢"}]
    assert reconstruct({"dialogue": two_customer_turns, "ops_log": []})[0] is None


def test_missing_ops_are_detected_by_grounding_or_preconditions():
    messages = [
        {"role": "user", "content": "查下可用资金"},
        {"role": "assistant", "content": "您当前可用资金为5200.50元。"},
    ]
    assert ungrounded_refs(messages) == ["5200.50"]
    messages.insert(1, {"role": "user", "content": '<tool_response>\n{"cash_available": "5200.50"}\n</tool_response>'})
    assert ungrounded_refs(messages) == []

    opened_without_check = [
        {"role": "user", "content": "开通科创板"},
        {"role": "assistant", "content": '<tool_call>\n{"name": "open_permission", "arguments": {"permission": "star"}}\n</tool_call>'},
    ]
    assert missing_preconditions(opened_without_check) == ["open_permission 之前缺少 check_permission_eligibility"]


def test_build_dataset_filters_and_reports(tmp_path):
    raw = tmp_path / "raw.jsonl"
    write_jsonl(raw, RECORDS)
    report = build_dataset(raw, tmp_path / "processed", SECRET)
    kept = read_jsonl(tmp_path / "processed/sft_train.jsonl") + read_jsonl(tmp_path / "processed/sft_val.jsonl")
    assert report["total_sessions"] == len(RECORDS) == len(kept) + sum(report["dropped"].values())
    assert report["dropped"]["质检不通过"] == sum(not record["qa"]["passed"] for record in RECORDS)
    # 违规和乱转人工的会话必须全部被挡住；日志缺失只能挡住一部分
    survived = report["noise_survived_filter"]
    assert "compliance_slip" not in survived and "lazy_transfer" not in survived
    assert 0 < survived.get("ops_missing", 0) < report["noise_injected"]["ops_missing"]
    assert all("_sim" not in row and "customer" not in row for row in kept)

    unfiltered = build_dataset(raw, tmp_path / "unfiltered", SECRET, apply_quality_filter=False)
    assert sum(unfiltered["kept"].values()) == len(RECORDS)


def test_sharegpt_export_alternates_roles():
    record = next(r for r in RECORDS if r["_sim"]["noise"] == "clean" and r["ops_log"])
    cleaned, _ = desensitize(record, SECRET)
    messages, _ = reconstruct(cleaned)
    row = to_sharegpt({"channel": cleaned["channel"], "messages": messages})
    for index, turn in enumerate(row["conversations"]):
        expected = ("human", "observation") if index % 2 == 0 else ("gpt", "function_call")
        assert turn["from"] in expected
    assert any(turn["from"] == "function_call" for turn in row["conversations"])
    assert json.loads(row["tools"])[0]["name"] == "verify_identity"
