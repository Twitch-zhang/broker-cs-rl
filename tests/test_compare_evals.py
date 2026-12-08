"""scripts/compare_evals.py 的单元测试。脚本不在包里，按文件路径加载。"""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_evals.py"
_spec = importlib.util.spec_from_file_location("compare_evals", _SCRIPT)
assert _spec is not None and _spec.loader is not None
compare_evals = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_evals)


def test_mcnemar_exact():
    assert compare_evals.mcnemar_exact(0, 0) == 1.0
    assert compare_evals.mcnemar_exact(5, 5) == 1.0
    # 5 个不一致的任务全部偏向同一边：2 * (1/2)^5
    assert compare_evals.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert compare_evals.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert compare_evals.mcnemar_exact(16, 19) == pytest.approx(0.736, abs=1e-3)


def _episode(reply: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "渠道：电话热线"},
            {"role": "user", "content": "帮我重置密码，身份证后四位4581"},
            {"role": "assistant", "content": '<tool_call>\n{"name": "send_password_reset_link", "arguments": {}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"success": true, "sent_to_phone_tail": "2257", "cash": "34059.93"}\n</tool_response>'},
            {"role": "assistant", "content": reply},
        ]
    }


def test_ungrounded_numbers_flags_miscopied_tail():
    assert compare_evals.ungrounded_numbers(_episode("已向您尾号2572的预留手机发送重置链接。")) == ["2572"]


def test_ungrounded_numbers_accepts_grounded_and_ignores_amounts():
    # 尾号与工具结果一致；两位小数的金额由项目评分负责，这里不重复检查；两位数不在检查范围内
    reply = "已向您尾号2257的预留手机发送重置链接，请在30分钟内完成。可用资金99999.99元。"
    assert compare_evals.ungrounded_numbers(_episode(reply)) == []


def test_ungrounded_numbers_skips_tool_calls():
    episode = _episode("好的。")
    episode["messages"].append({"role": "assistant", "content": '<tool_call>\n{"name": "verify_identity", "arguments": {"id_last4": "9999"}}\n</tool_call>'})
    assert compare_evals.ungrounded_numbers(episode) == []


def test_bootstrap_ci_brackets_the_mean():
    import random

    differences = [1.0] * 30 + [0.0] * 60 + [-1.0] * 10
    low, high = compare_evals.bootstrap_ci(differences, random.Random(0))
    assert low < 0.2 < high
    assert low > 0.0  # 均值 0.2、100 个样本时，区间不应包含 0
