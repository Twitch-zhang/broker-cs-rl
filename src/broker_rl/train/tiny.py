"""构建一个从零初始化的微型语言模型，用来在 CPU 上验证整条训练链路。

它不是为了效果，而是为了让“SFT -> 强化学习 -> 评测”的每一行代码都能在没有
GPU、不下载任何权重的机器上真实跑起来，并且几分钟内看到奖励曲线的变化。
微型模型用的就是 Qwen2 的网络结构（旋转位置编码、RMSNorm、SwiGLU），只是
尺寸小、权重随机初始化，因此和真正的 Qwen 走同一套训练代码，LoRA 挂载的
模块名也相同，区别只在配置文件。

分词器是在本项目语料上现训的 BPE。数字被强制切成单个字符：身份核验要把客户
报出的四位数原样抄进工具参数，数字若被合并成整块，模型就很难学会逐位复制。
"""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Iterable
from pathlib import Path

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
SPECIAL_TOKENS = ["<|pad|>", "<unk>", "<|im_start|>", "<|im_end|>"]
PROTOCOL_TOKENS = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]


def build_tiny_model(
    corpus: Iterable[str],
    out_dir: Path,
    vocab_size: int = 4000,
    n_embd: int = 256,
    n_layer: int = 4,
    n_head: int = 4,
    n_positions: int = 2048,
    seed: int = 0,
) -> dict[str, int]:
    import torch
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    # 数字、空白、标点、下划线各自独立成词，其余连续的文字交给 BPE 合并
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"\d|\s|[^\w\s]|_"), behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, show_progress=False)
    tokenizer.train_from_iterator(corpus, trainer)
    # 协议标签作为普通的整词加入：解码时不会像特殊符号那样被跳过
    tokenizer.add_tokens([AddedToken(token, special=False, normalized=False) for token in PROTOCOL_TOKENS])

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<|pad|>",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
        clean_up_tokenization_spaces=False,
        model_max_length=n_positions,
    )
    fast.chat_template = CHATML_TEMPLATE

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=len(fast),
        max_position_embeddings=n_positions,
        hidden_size=n_embd,
        intermediate_size=n_embd * 4,
        num_hidden_layers=n_layer,
        num_attention_heads=n_head,
        num_key_value_heads=n_head,
        attention_dropout=0.0,
        tie_word_embeddings=True,
        bos_token_id=fast.eos_token_id,
        eos_token_id=fast.eos_token_id,
        pad_token_id=fast.pad_token_id,
    )
    model = Qwen2ForCausalLM(config)

    out_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(out_dir)
    model.save_pretrained(out_dir)
    return {"vocab_size": len(fast), "parameters": sum(p.numel() for p in model.parameters())}


# ---------- 抄写预训练 ----------
#
# Qwen 这类模型在预训练里早就学会了“把上文出现过的数字原样抄下来”。从零初始化
# 的微型模型没有这个能力，而客服任务处处要用：把客户报的尾号填进工具参数、把
# 工具返回的金额写进回复。只靠两千多通完整会话做 SFT，模型学会了流程，却一位
# 数字都抄不对（见 docs/03）。
#
# 这里给微型模型补一段最小的预训练，题目有两种：
# - 合成题：随机的“字段=数值”，要求把数值抄出来。由易到难出题。
# - 真实片段：从会话里截取“前几条消息 -> 客服的一次输出”，把其中被抄写的数字串
#   换成随机数字（背不下来，只能抄），只在这次输出的数字上计算损失。
# 两种题一上来就混在一起出最难的，实测学不会；必须从“原样抄一个数值”开始。
# 各种做法的实测数字见 docs/03。

_DIGIT_RUN = re.compile(r"\d+")


def _copied_runs(messages: list[dict[str, str]], index: int, start: int) -> set[str]:
    """第 index 条客服输出里，哪些数字串在 [start, index) 的客户发言或工具结果里出现过。"""
    seen: set[str] = set()
    for message in messages[start:index]:
        if message["role"] != "assistant":
            seen.update(_DIGIT_RUN.findall(message["content"]))
    return seen & set(_DIGIT_RUN.findall(messages[index]["content"]))


def make_copy_drill(messages: list[dict[str, str]], rng: random.Random, max_context: int = 3) -> list[dict[str, str]] | None:
    """从一通会话（不含系统提示词）里截一个抄写片段，最后一条是要学的客服输出。

    会话里没有任何抄写行为时返回 None。
    """
    candidates = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        for context in range(1, max_context + 1, 2):  # 片段必须从客户一侧的消息开始
            start = index - context
            if start >= 0 and _copied_runs(messages, index, start):
                candidates.append((start, index))
    if not candidates:
        return None
    start, index = rng.choice(candidates)
    mapping = {run: "".join(rng.choice("0123456789") for _ in run) for run in sorted(_copied_runs(messages, index, start))}
    return [
        {"role": message["role"], "content": _DIGIT_RUN.sub(lambda match: mapping.get(match.group(), match.group()), message["content"])}
        for message in messages[start : index + 1]
    ]


_JSON_KEY = re.compile(r'"([a-z_0-9]+)":')


def collect_keys(sessions: list[list[dict[str, str]]]) -> list[str]:
    """语料里出现过的 JSON 字段名，用作合成抄写题的键。"""
    keys: set[str] = set()
    for messages in sessions:
        for message in messages:
            keys.update(_JSON_KEY.findall(message["content"]))
    return sorted(keys)


def _random_value(rng: random.Random) -> str:
    def digits(count: int) -> str:
        return "".join(rng.choice("0123456789") for _ in range(count))

    kind = rng.choice(["tail", "amount", "amount", "integer", "ticket", "clock"])
    if kind == "tail":
        return digits(4)
    if kind == "amount":
        return f"{digits(rng.randint(1, 7))}.{digits(2)}"
    if kind == "integer":
        return digits(rng.randint(1, 6))
    if kind == "ticket":
        return "TK" + digits(8)
    return f"{digits(2)}:{digits(2)}"


def make_synthetic_drill(keys: list[str], rng: random.Random, difficulty: float = 1.0) -> list[dict[str, str]]:
    """合成的键值抄写题：给出几个“字段=随机数值”，要求按指定字段把数值抄出来。

    几乎每个被监督的 token 都是抄写，信号比真实片段密得多，用来尽快形成
    “按字段名找到数值、再逐位抄完”的能力。正反两个方向各占一半，对应真实任务里
    “工具结果 -> 回复”和“客户发言 -> 工具参数”两种抄写。

    difficulty 在 0 到 1 之间，控制题目的最大难度，供课程式训练由易到难使用：
    0 只出“原样抄一个数值”，随后是单字段，接近 1 时才出现多字段里按名查找。
    实测一上来就出最难的题，模型一千多步都学不会抄写；从原样抄写开始，
    一百步就能学会（见 docs/03）。
    """
    if rng.random() >= difficulty * 4:  # 难度低于 0.25 时，有一部分题是最简单的原样抄写
        value = _random_value(rng)
        return [{"role": "user", "content": value}, {"role": "assistant", "content": value}]
    max_keys = 1 + round(5 * max(0.0, min(1.0, (difficulty - 0.25) / 0.5)))  # 0.25 时 1 个字段，0.75 起最多 6 个
    record = {key: _random_value(rng) for key in rng.sample(keys, rng.randint(1, max_keys))}
    asked = rng.sample(sorted(record), rng.randint(1, min(3, len(record))))
    as_json = json.dumps(record, ensure_ascii=False)
    as_text = "，".join(f"{key}是{value}" for key, value in record.items())
    if rng.random() < 0.5:
        return [{"role": "user", "content": as_json}, {"role": "assistant", "content": "，".join(f"{key}为{record[key]}" for key in asked)}]
    return [{"role": "user", "content": as_text}, {"role": "assistant", "content": json.dumps({key: record[key] for key in asked}, ensure_ascii=False)}]


def encode_copy_drill(tokenizer, messages: list[dict[str, str]], end_id: int, digits_only: bool = False) -> tuple[list[int], list[int]]:
    """编码一个抄写片段，只监督最后一条客服输出。

    digits_only=True 时进一步只监督其中的数字 token，用于从真实会话截取的片段。
    片段只有前几条消息，客户的诉求往往不在里面；如果监督整条输出，“核验通过之后
    下一步做什么”这类样本就是在教模型不看诉求、凭先验选流程，这个训练信号本身是
    错的。数字从哪里抄是片段内能确定的，所以只监督数字。合成题自成一体，仍然监督
    整条输出。
    """
    from broker_rl.train.modeling import build_sft_example, encode_prompt

    ids, labels = build_sft_example(tokenizer, messages, end_id)
    start = len(encode_prompt(tokenizer, messages[:-1]))
    labels[:start] = [-100] * start
    if digits_only:
        digit_ids = set(tokenizer.convert_tokens_to_ids(list("0123456789")))
        labels = [label if label in digit_ids else -100 for label in labels]
    return ids, labels


def digit_accuracy(model, tokenizer, examples: list[tuple[list[int], list[int]]], device, batch_size: int = 64) -> float:
    """教师强制下，标签里的数字 token 有多少被预测对。随机猜是 10%。"""
    import torch

    from broker_rl.train.sft import collate

    digit_ids = torch.tensor(tokenizer.convert_tokens_to_ids(list("0123456789")), device=device)
    correct, total = 0, 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(examples), batch_size):
            batch = collate(examples[offset : offset + batch_size], tokenizer.pad_token_id, device)
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            predicted = logits[:, :-1].argmax(-1)
            target = batch["labels"][:, 1:]
            is_digit = torch.isin(target, digit_ids)
            correct += int((predicted[is_digit] == target[is_digit]).sum())
            total += int(is_digit.sum())
    model.train(was_training)
    return correct / max(total, 1)


def pretrain_copy(
    model_dir: Path,
    sessions: list[list[dict[str, str]]],
    system_prompts: list[str],
    steps: int = 3000,
    batch_size: int = 32,
    lr: float = 1e-3,
    synthetic_ratio: float = 0.5,
    seed: int = 0,
    log_every: int = 250,
    holdout: int = 200,
    device: str = "cpu",
) -> dict[str, float]:
    """在抄写题上预训练 model_dir 里的微型模型，原地覆盖保存。

    sessions 是若干通会话的消息列表（不含系统提示词）。最后 holdout 通会话不参与
    训练，用它们的片段度量抄写准确率。

    训练按课程由易到难（progress 为已完成的步数占比）：
    - 合成题难度从“原样抄一个数值”线性升到“多字段里按名查找”，progress=0.5 时到顶。
    - 前 25% 的步数只做合成题；之后真实会话片段的占比线性上升，progress=0.5 起
      稳定在 1 - synthetic_ratio。
    """
    import torch

    from broker_rl.train.modeling import end_token_id, load_policy, pick_device
    from broker_rl.train.sft import collate

    if len(sessions) <= holdout:
        raise ValueError(f"会话数 {len(sessions)} 不足以留出 {holdout} 通做验证")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = pick_device(device)  # 默认 cpu：本项目只在 CPU 上验证过微型模型
    model, tokenizer, _ = load_policy(str(model_dir), device)
    end_id = end_token_id(tokenizer)

    keys = collect_keys(sessions)

    progress = 0.0  # 已完成的步数占比，由训练循环更新

    def sample(pool: list[list[dict[str, str]]], synthetic: float = 0.0, difficulty: float = 1.0) -> tuple[list[int], list[int]]:
        drill = make_synthetic_drill(keys, rng, difficulty) if rng.random() < synthetic else None
        from_session = drill is None
        while drill is None:
            drill = make_copy_drill(rng.choice(pool), rng)
        return encode_copy_drill(tokenizer, [{"role": "system", "content": rng.choice(system_prompts)}, *drill], end_id, digits_only=from_session)

    def batches(pool: list[list[dict[str, str]]]):
        """无限地产出批次。每次先攒一大池片段按长度排序再切批，减少填充浪费。"""
        while True:
            difficulty = min(1.0, progress / 0.5)
            real = (1.0 - synthetic_ratio) * max(0.0, min(1.0, (progress - 0.25) / 0.25))
            drills = sorted((sample(pool, 1.0 - real, difficulty) for _ in range(batch_size * 16)), key=lambda example: len(example[0]))
            chunks = [drills[offset : offset + batch_size] for offset in range(0, len(drills), batch_size)]
            rng.shuffle(chunks)
            yield from chunks

    train_pool, val_pool = sessions[:-holdout], sessions[-holdout:]
    val_examples = sorted((sample(val_pool) for _ in range(400)), key=lambda example: len(example[0]))
    val_synthetic = sorted((sample(val_pool, 1.0) for _ in range(200)), key=lambda example: len(example[0]))
    stream = batches(train_pool)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup = max(1, steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
    )
    model.train()
    running = 0.0
    accuracy = digit_accuracy(model, tokenizer, val_examples, device)
    print(f"抄写预训练  step=0  digit_acc={accuracy:.3f}", flush=True)
    for step in range(1, steps + 1):
        progress = (step - 1) / steps
        batch = collate(next(stream), tokenizer.pad_token_id, device)
        loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        running += loss.item()
        if step % log_every == 0 or step == steps:
            accuracy = digit_accuracy(model, tokenizer, val_examples, device)
            synthetic_accuracy = digit_accuracy(model, tokenizer, val_synthetic, device)
            count = log_every if step % log_every == 0 else step % log_every
            print(f"抄写预训练  step={step}  loss={running / count:.4f}  digit_acc={accuracy:.3f}  synthetic_digit_acc={synthetic_accuracy:.3f}", flush=True)
            running = 0.0
    model.save_pretrained(model_dir)
    return {"digit_accuracy": accuracy, "steps": steps}
