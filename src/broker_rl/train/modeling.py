"""模型的加载、保存、生成和对数概率计算。SFT、强化学习、评测共用这一层。

策略目录的两种形态：
- 全量权重：目录本身就是一个完整模型（微型模型用这种）。
- LoRA 适配器：目录里是适配器权重，外加 policy_meta.json 记录基座模型和需要
  依次合并的适配器链。例如 SFT 产出适配器 A，强化学习在“基座+A”之上再训练
  适配器 B，那么 B 的 meta 就是 {base_model, adapters: [A, B]}。
  这样强化学习阶段的参考策略（KL 约束的对象）正好是“关闭适配器 B 的模型”，
  不需要在显存里再放一份完整的模型副本。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

META_FILE = "policy_meta.json"
END_OF_TURN = "<|im_end|>"


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def read_meta(policy_dir: str) -> dict[str, Any]:
    meta_path = Path(policy_dir) / META_FILE
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {"base_model": policy_dir, "adapters": []}


def load_policy(
    policy_dir: str,
    device: torch.device,
    lora: dict[str, Any] | None = None,
    gradient_checkpointing: bool = False,
    attn_implementation: str | None = None,
):
    """加载策略；传入 lora 配置时，在其之上新建一个可训练的 LoRA 适配器。

    返回 (模型, 分词器, meta)。meta 描述的是加载进来的策略，不含新建的适配器。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta = read_meta(policy_dir)
    tokenizer_dir = policy_dir if (Path(policy_dir) / "tokenizer_config.json").exists() else meta["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # GPU 上用 bf16 省一半显存；CPU 和 MPS 保持默认的 float32
    load_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16} if device.type == "cuda" else {}
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(meta["base_model"], **load_kwargs)
    if meta["adapters"]:
        from peft import PeftModel

        for adapter in meta["adapters"]:
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    if lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=lora.get("r", 16),
                lora_alpha=lora.get("alpha", 32),
                lora_dropout=lora.get("dropout", 0.0),
                target_modules=lora.get("target_modules"),
                task_type="CAUSAL_LM",
            ),
        )
    if gradient_checkpointing:
        model.config.use_cache = False
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        if lora and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.to(device)
    return model, tokenizer, meta


def is_lora(model) -> bool:
    """模型当前是否包着一个可训练的 LoRA 适配器。

    不能用 hasattr(model, "peft_config") 判断：适配器合并卸载之后，基座模型上
    仍然残留这个属性。
    """
    return type(model).__module__.split(".")[0] == "peft"


def save_policy(model, tokenizer, out_dir: str, parent_meta: dict[str, Any]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    if is_lora(model):
        meta = {"base_model": parent_meta["base_model"], "adapters": [*parent_meta["adapters"], str(out)]}
        (out / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def end_token_id(tokenizer) -> int:
    token_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    if token_id is None or token_id == tokenizer.unk_token_id:
        return tokenizer.eos_token_id
    return token_id


def context_limit(model) -> int:
    config = model.config
    return int(getattr(config, "n_positions", None) or getattr(config, "max_position_embeddings", 4096))


def encode_prompt(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    return list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))


def build_sft_example(tokenizer, messages: list[dict[str, str]], end_id: int) -> tuple[list[int], list[int]]:
    """把一整通会话编码成一条训练样本，只在客服的输出上计算损失。

    标签为 -100 的位置不计损失。每个客服回合的监督范围是“回复内容 + 结束符”，
    结束符必须学，否则模型不知道何时停。
    """
    ids = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    labels = [-100] * len(ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        start = len(tokenizer.apply_chat_template(messages[:index], tokenize=True, add_generation_prompt=True))
        end = len(tokenizer.apply_chat_template(messages[: index + 1], tokenize=True, add_generation_prompt=False))
        while end > start and ids[end - 1] != end_id:  # 去掉结束符之后的换行等模板字符
            end -= 1
        labels[start:end] = ids[start:end]
    return ids, labels


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompts: list[list[int]],
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_p: float = 1.0,
    batch_size: int = 32,
) -> list[list[int]]:
    """批量生成。返回每条提示词对应的补全 token（含结束符，如果生成了的话）。

    temperature=0 表示贪心解码。按长度排序后分批，减少填充带来的浪费。
    """
    end_id = end_token_id(tokenizer)
    pad_id = tokenizer.pad_token_id
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    results: list[list[int]] = [[] for _ in prompts]
    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    model.eval()
    for offset in range(0, len(order), batch_size):
        chunk = order[offset : offset + batch_size]
        width = max(len(prompts[i]) for i in chunk)
        input_ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        attention = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, i in enumerate(chunk):  # 左填充：生成时新 token 紧跟在真实内容之后
            input_ids[row, width - len(prompts[i]) :] = torch.tensor(prompts[i])
            attention[row, width - len(prompts[i]) :] = 1
        sampling: dict[str, Any] = {"do_sample": False}
        if temperature > 0:
            sampling = {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": 0}
        output = model.generate(
            input_ids=input_ids.to(device),
            attention_mask=attention.to(device),
            max_new_tokens=max_new_tokens,
            eos_token_id=end_id,
            pad_token_id=pad_id,
            **sampling,
        )
        for row, i in enumerate(chunk):
            completion = output[row, width:].tolist()
            if end_id in completion:
                completion = completion[: completion.index(end_id) + 1]
            else:
                completion = [token for token in completion if token != pad_id]
            results[i] = completion
    model.config.use_cache = prev_use_cache
    model.train(was_training)
    return results


def decode_completion(tokenizer, completion: list[int]) -> str:
    end_id = end_token_id(tokenizer)
    tokens = completion[:-1] if completion and completion[-1] == end_id else completion
    return tokenizer.decode(tokens, skip_special_tokens=True)


def completion_logits(model, prompts: list[list[int]], completions: list[list[int]], device: torch.device, pad_id: int) -> tuple[Tensor, Tensor, Tensor]:
    """教师强制地重算一遍补全部分每个位置的输出分布。

    返回 (logits, targets, mask)：
    - logits  [B, T, V] 第 t 个补全 token 位置上的输出
    - targets [B, T]    实际采样到的 token
    - mask    [B, T]    真实 token 为 1，填充为 0
    T 是这一批里最长的补全长度。是否保留梯度由调用方的上下文决定。
    """
    batch = len(prompts)
    width = max(len(p) + len(c) for p, c in zip(prompts, completions, strict=True))
    longest = max(len(c) for c in completions)
    input_ids = torch.full((batch, width), pad_id, dtype=torch.long)
    attention = torch.zeros((batch, width), dtype=torch.long)
    gather = torch.zeros((batch, longest), dtype=torch.long)
    targets = torch.zeros((batch, longest), dtype=torch.long)
    mask = torch.zeros((batch, longest), dtype=torch.float32)
    for row, (prompt, completion) in enumerate(zip(prompts, completions, strict=True)):
        sequence = prompt + completion
        input_ids[row, : len(sequence)] = torch.tensor(sequence)
        attention[row, : len(sequence)] = 1
        count = len(completion)
        # 第 t 个补全 token 由它前一个位置的输出预测
        gather[row, :count] = torch.arange(len(prompt) - 1, len(prompt) - 1 + count)
        targets[row, :count] = torch.tensor(completion)
        mask[row, :count] = 1.0
    logits = model(input_ids=input_ids.to(device), attention_mask=attention.to(device)).logits
    gather = gather.to(device)
    picked = logits.gather(1, gather.unsqueeze(-1).expand(-1, -1, logits.size(-1)))
    return picked.float(), targets.to(device), mask.to(device)


def sequence_token_logprobs(
    model,
    sequences: list[list[int]],
    positions: list[list[int]],
    device: torch.device,
    pad_id: int,
    return_log_dist: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """对整条（可包含多轮对话的）序列做单次前向，并只收集指定客服 token 位置的对数概率。

    - sequences[b]: 完整 token id 序列
    - positions[b]: 需要预测的 token 在 sequences[b] 中的下标列表（每个位置 i 由 logits[i - 1] 预测）

    相比把多轮对话拆成 K 条 (prompt, completion) 分别前向，单次前向把前缀计算从 O(K^2)
    降到 O(K)，且在因果注意力下每个位置的对数概率数学上完全一致。
    返回 (token_logp [B, T], mask [B, T], 可选 log_dist [B, T, V])。
    """
    import torch.nn.functional as F

    batch = len(sequences)
    width = max(len(seq) for seq in sequences)
    longest = max(len(pos) for pos in positions)
    input_ids = torch.full((batch, width), pad_id, dtype=torch.long)
    attention = torch.zeros((batch, width), dtype=torch.long)
    gather = torch.zeros((batch, longest), dtype=torch.long)
    targets = torch.zeros((batch, longest), dtype=torch.long)
    mask = torch.zeros((batch, longest), dtype=torch.float32)

    for row, (seq, pos) in enumerate(zip(sequences, positions, strict=True)):
        input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention[row, : len(seq)] = 1
        count = len(pos)
        if count == 0:
            continue
        pos_tensor = torch.tensor(pos, dtype=torch.long)
        gather[row, :count] = pos_tensor - 1
        targets[row, :count] = torch.tensor([seq[i] for i in pos], dtype=torch.long)
        mask[row, :count] = 1.0

    logits = model(input_ids=input_ids.to(device), attention_mask=attention.to(device)).logits
    gather_dev = gather.to(device)
    picked = logits.gather(1, gather_dev.unsqueeze(-1).expand(-1, -1, logits.size(-1))).float()
    log_dist = F.log_softmax(picked, dim=-1)
    token_logp = log_dist.gather(-1, targets.to(device).unsqueeze(-1)).squeeze(-1)
    return token_logp, mask.to(device), (log_dist if return_log_dist else None)


def assistant_positions_from_messages(tokenizer, messages: list[dict[str, str]], end_id: int, target_indices: set[int] | None = None) -> tuple[list[int], list[int]]:
    """把会话编码为完整 token 序列，并返回目标客服回合（默认全部客服回合）的 token 下标。"""
    ids = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    positions: list[int] = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        if target_indices is not None and index not in target_indices:
            continue
        start = len(tokenizer.apply_chat_template(messages[:index], tokenize=True, add_generation_prompt=True))
        end = len(tokenizer.apply_chat_template(messages[: index + 1], tokenize=True, add_generation_prompt=False))
        while end > start and ids[end - 1] != end_id:
            end -= 1
        positions.extend(range(start, end))
    return ids, positions
