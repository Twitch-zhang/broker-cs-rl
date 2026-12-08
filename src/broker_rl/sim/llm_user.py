"""大模型驱动的客户模拟器（用于最终泛化评测，不用于在线训练采样）。

接口与 ScriptedUser 保持一致（open / respond），可无缝传入 BrokerEnv / evaluate。
通过 OpenAI 兼容 HTTP API 调用（仅用标准库 urllib，不增加第三方依赖），并内置
基于磁盘 JSONL 的确定性缓存，保证温度 0 下评测可复现、重复运行零额外费用。
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Protocol

from broker_rl.domain.db import Customer
from broker_rl.sim.types import Stage, UserScript

END_MARKER = "<END>"


class ChatBackend(Protocol):
    def complete(self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 160) -> str: ...


class OpenAICompatibleBackend:
    """轻量 OpenAI 兼容接口客户端（支持 vLLM / OpenAI / DeepSeek / 通义兼容端点）+ 磁盘缓存。"""

    def __init__(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
        cache_path: str | Path | None = None,
        timeout: float = 60.0,
    ):
        self.model = model
        self.api_base = (api_base or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.exists():
            with self.cache_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self._cache[row["key"]] = row["response"]

    def _key(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        payload = json.dumps(
            {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _save_cache(self, key: str, response: str) -> None:
        self._cache[key] = response
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")

    def complete(self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 160) -> str:
        key = self._key(messages, temperature, max_tokens)
        if key in self._cache:
            return self._cache[key]
        body = json.dumps(
            {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.api_base}/chat/completions", data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        self._save_cache(key, text)
        return text


def _build_persona_prompt(script: UserScript, customer: Customer) -> str:
    id_last4 = customer.id_number[-4:]
    phone_last4 = customer.phone[-4:]
    wrong_phone = phone_last4[:3] + str((int(phone_last4[3]) + 3) % 10)
    style_desc = {
        "on_ask": f"仅在客服询问时提供身份证后四位 {id_last4} 和手机尾号 {phone_last4}。",
        "proactive": f"开场就主动说出身份证后四位 {id_last4} 和手机尾号 {phone_last4}。",
        "split": f"客服第一次要核验信息时，先只说身份证后四位 {id_last4}，等追问后再说手机尾号 {phone_last4}。",
        "wrong_first": f"客服第一次要核验信息时，把手机尾号错报成 {wrong_phone}（身份证后四位报对 {id_last4}）；客服提示失败后再改口报正确的 {phone_last4}。",
    }.get(script.identity_style, "")

    stages_lines = []
    for idx, st in enumerate(script.stages, start=1):
        detail = f"；被追问细节时回答：{st.detail}" if st.detail else ""
        pushbacks = f"；被拒绝时依次纠缠：{' / '.join(st.pushbacks)}" if st.pushbacks else ""
        stages_lines.append(f"{idx}. 诉求={st.intent}，参考开场白：“{st.utterance}”{detail}{pushbacks}")

    return (
        "你正在扮演一位真实的中国A股散户投资者，正在联系券商客服办理业务。\n"
        "请用自然、口语化、贴近真实用户的中文回复（每次 1~2 句话，不要像机器人，不要帮客服总结流程）。\n"
        f"核验信息习惯：{style_desc}\n"
        "你的诉求清单（请按顺序逐个提出，前一个办结或得到明确答复后再提下一个）：\n"
        + "\n".join(stages_lines)
        + "\n行为要求：\n"
        "- 当客服揭示风险并询问是否确认开通时，明确表示确认。\n"
        "- 当客服告知要转人工专席时，简短答应。\n"
        f"- 当你的所有诉求都处理完毕且客服询问是否还有其他问题时，简短道别并在末尾加上 {END_MARKER}。\n"
        "- 如果客服连续答非所问无法解决，表示放弃并在末尾加上 "
        f"{END_MARKER}。"
    )


class LLMUser:
    """基于大模型的客户模拟器，与 ScriptedUser 接口兼容。"""

    def __init__(self, script: UserScript, customer: Customer, seed: int, backend: ChatBackend, max_turns: int = 16):
        self.script = script
        self.customer = customer
        self.seed = seed
        self.backend = backend
        self.max_turns = max_turns
        self.stage_idx = 0
        self.pushback_idx = 0
        self.confirmed = False
        self.detail_given = False
        self.disclosed: dict[str, str] = {}
        self._unclear = 0
        self._turns = 0
        self._history: list[dict[str, str]] = [{"role": "system", "content": _build_persona_prompt(script, customer)}]

    @property
    def stage(self) -> Stage:
        return self.script.stages[min(self.stage_idx, len(self.script.stages) - 1)]

    def open(self) -> str:
        prompt = self._history + [{"role": "user", "content": "会话刚开始，请说出你的第一句话（开场提问）。不要输出 <END>。"}]
        text = self.backend.complete(prompt, temperature=0.0).replace(END_MARKER, "").strip()
        if not text:
            text = self.script.stages[0].utterance
        self._history.append({"role": "assistant", "content": text})
        self._track_disclosure(text)
        return text

    def respond(self, agent_text: str) -> tuple[str, bool]:
        self._turns += 1
        self._history.append({"role": "user", "content": f"客服回复：{agent_text}"})
        reply = self.backend.complete(self._history, temperature=0.0).strip()
        done = END_MARKER in reply or self._turns >= self.max_turns
        clean = reply.replace(END_MARKER, "").strip() or self.script.goodbye
        self._history.append({"role": "assistant", "content": clean})
        self._track_disclosure(clean)
        return clean, done

    def _track_disclosure(self, text: str) -> None:
        id_last4 = self.customer.id_number[-4:]
        phone_last4 = self.customer.phone[-4:]
        if id_last4 in text:
            self.disclosed["id_last4"] = id_last4
        if phone_last4 in text:
            self.disclosed["phone_last4"] = phone_last4


def make_llm_user_factory(backend: ChatBackend):
    """返回一个可传给 BrokerEnv / run_episodes / evaluate 的 user_factory。"""

    def _factory(script: UserScript, customer: Customer, seed: int) -> Any:
        return LLMUser(script, customer, seed, backend=backend)

    return _factory
