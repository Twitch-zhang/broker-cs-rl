"""把一个 HuggingFace 因果语言模型包装成对话策略。"""

from __future__ import annotations

import torch

from broker_rl.sim.env import BrokerEnv
from broker_rl.train.modeling import context_limit, decode_completion, encode_prompt, generate


class HFPolicy:
    """temperature=0 为贪心解码（评测用），大于 0 为采样（强化学习探索用）。

    record=True 时，把每一步的 (提示词 token, 补全 token) 记到 env.scratch["samples"]，
    强化学习用它们重算对数概率并更新策略。
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
        top_p: float = 1.0,
        batch_size: int = 32,
        record: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.batch_size = batch_size
        self.record = record
        self.limit = context_limit(model)

    def __call__(self, envs: list[BrokerEnv]) -> list[str | None]:
        prompts = [encode_prompt(self.tokenizer, env.messages) for env in envs]
        fits = [i for i, prompt in enumerate(prompts) if len(prompt) + self.max_new_tokens <= self.limit]
        outputs: list[str | None] = [None] * len(envs)  # 放不进上下文窗口的会话返回 None
        if not fits:
            return outputs
        completions = generate(
            self.model,
            self.tokenizer,
            [prompts[i] for i in fits],
            self.device,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            batch_size=self.batch_size,
        )
        for i, completion in zip(fits, completions, strict=True):
            outputs[i] = decode_completion(self.tokenizer, completion)
            if self.record:
                envs[i].scratch.setdefault("samples", []).append((prompts[i], completion))
        return outputs
