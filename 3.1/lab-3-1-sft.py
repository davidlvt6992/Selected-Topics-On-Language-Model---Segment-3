"""Lab 3-1: Supervised fine-tuning for a small tool-using assistant.

This lab uses a small pretrained language model.
The model is pretrained: it already "knows" language; you will teach it the following assistant protocol:
    user request -> JSON tool call / a structured refusal.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

IGNORE_INDEX = -100
CHAT_PREFIX = "<|im_start|>"
CHAT_SUFFIX = "<|im_end|>"


@dataclass
class Config:
    seed: int = 17
    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model_name: str = "HuggingFaceTB/SmolLM2-135M"
    max_length: int = 256
    action_only_steps: int = 400
    mixed_steps: int = 500
    learning_rate: float = 1e-4
    lora_rank: int = 8
    print_every: int = 100

    # Optional ablation: predict all non-padding tokens rather than only the
    # assistant completion. The default is the objective used in this lab.
    train_on_prompt: bool = False

    eval_examples: int = 48
    max_new_tokens: int = 64

    data_dir: Path = Path(__file__).parent / "lab-3-1-sft-data"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_jsonl(path: Path) -> list[dict[str, str]]:
    """Load one fixed SFT split supplied with the lab."""
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def chat_prefix(prompt: str) -> str:
    """Serialize the context the model sees before it generates an answer."""
    return f"{CHAT_PREFIX}user\n{prompt}{CHAT_SUFFIX}\n{CHAT_PREFIX}assistant\n"


def format_sft_example(
    tokenizer,
    example: dict[str, str],
    config: Config,
) -> dict[str, torch.Tensor]:
    """Tokenize one conversation and mark the tokens included in SFT loss."""
    # The model receives the whole conversation, but response-only SFT assigns
    # loss only to the answer: prompt labels are set to IGNORE_INDEX.
    prompt_text = chat_prefix(example["prompt"])
    full_text = f"{prompt_text}{example['completion']}{CHAT_SUFFIX}\n"
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    input_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    if len(input_ids) > config.max_length:
        raise ValueError("This lab's examples must fit within Config.max_length.")

    labels = input_ids.copy()
    if not config.train_on_prompt:
        labels[: len(prompt_ids)] = [IGNORE_INDEX] * len(prompt_ids)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def make_dataset(
    examples: list[dict[str, str]],
    tokenizer,
    config: Config,
) -> list[dict[str, torch.Tensor]]:
    """Tokenize the fixed examples before the training loop begins."""
    return [format_sft_example(tokenizer, example, config) for example in examples]


def make_loader(
    dataset: list[dict[str, torch.Tensor]],
    shuffle: bool,
) -> DataLoader:
    """Use batch size one so padding and collation are not part of this lab."""
    return DataLoader(dataset, batch_size=1, shuffle=shuffle)


def load_model_and_tokenizer(config: Config):
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForCausalLM.from_pretrained(config.model_name)
    model.config.use_cache = False
    model.to(config.device)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_rank,
        lora_alpha=config.lora_rank,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    return get_peft_model(model, lora_config), tokenizer


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute the SFT loss of a batch of conversations.

    Args:
        logits: model outputs, shape (batch, seq_len, vocab_size). logits[b, t]
            is computed from tokens 0..t of sequence b.
        labels: target token ids, shape (batch, seq_len), aligned with the
            input ids. Positions that receive no loss (the prompt and the
            padding) hold IGNORE_INDEX (a constant value marking padding).

    Returns:
        A scalar tensor: the mean next-token cross-entropy over every answer
        token in the batch (all non-IGNORE_INDEX labels of all sequences count
        equally).
    """
    trained_logits = logits[:,0:-1,:]
    trained_labels = labels[:,1:]
    cross_entropy = F.cross_entropy(
                                                trained_logits.flatten(0, 1),
                                                trained_labels.flatten(),
                                                ignore_index=IGNORE_INDEX,
                                                reduction="mean"
                                             )
    return cross_entropy


def train_step(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """Run one SFT update on one batch.

    Args:
        model: a causal LM. model(input_ids=...) returns an object whose
            .logits has shape (batch, seq_len, vocab_size).
        batch: {"input_ids": (batch, seq_len) long tensor,
            "labels": (batch, seq_len) long tensor}, as produced by
            make_dataset and make_loader.
        optimizer: the optimizer over the trainable parameters of model.
        device: the device the model lives on.

    Returns:
        The batch's sft_loss before the update, as a Python float. The model
        is left in training mode and its parameters are updated by exactly one
        optimizer step computed from this batch alone.

    Example:
        with the TinyLM, batch and SGD(lr=0.5) optimizer of test_3_1.py,
        train_step(model, batch, optimizer, "cpu") -> 2.1718459129333496,
        and calling it again returns a lower loss.
    """
    model.train()
    optimizer.zero_grad()
    input_ids = batch["input_ids"].to(device=device)
    labels = batch["labels"].to(device=device)
    logits = model(input_ids).logits
    loss = sft_loss(logits=logits, labels=labels)
    loss.backward()
    optimizer.step()
    return loss.item()

def train(model: nn.Module, loader: DataLoader, steps: int, config: Config) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    batches: Iterator[dict[str, torch.Tensor]] = iter(loader)
    recent_losses = []

    for step in range(1, steps + 1):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)

        recent_losses.append(train_step(model, batch, optimizer, config.device))
        if step % config.print_every == 0:
            mean_loss = sum(recent_losses) / len(recent_losses)
            print(f"step {step:>3}: train loss {mean_loss:.3f}")
            recent_losses = []


@torch.no_grad()
def response_loss(model: nn.Module, loader: DataLoader, device: str) -> float:
    """Evaluate only assistant tokens, even for the full-sequence ablation."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids=input_ids).logits[:, :-1]
        targets = labels[:, 1:]
        token_nll = F.cross_entropy(
            logits.flatten(0, 1),
            targets.flatten(),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        total_nll += token_nll.item()
        total_tokens += (targets != IGNORE_INDEX).sum().item()
    return total_nll / total_tokens


@torch.no_grad()
def generate_json(model: nn.Module, tokenizer, prompt: str, config: Config) -> str:
    model.eval()
    prompt_ids = tokenizer(
        chat_prefix(prompt),
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids
    prompt_ids = prompt_ids.to(config.device)
    end_id = tokenizer.convert_tokens_to_ids(CHAT_SUFFIX)
    generated = model.generate(
        prompt_ids,
        do_sample=False,
        max_new_tokens=config.max_new_tokens,
        eos_token_id=end_id,
        pad_token_id=end_id,
    )
    new_ids = generated[0, prompt_ids.size(1) :]
    return tokenizer.decode(new_ids, skip_special_tokens=False).split(CHAT_SUFFIX)[0]


def parse_json(text: str) -> dict | None:
    """Extract the first JSON object from a generated continuation.

    Small models sometimes continue after the tool call instead of immediately
    producing the chat end token. A production tool runner would extract the
    first complete call before validating it.
    """
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if match is None:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def evaluate_protocol(
    model: nn.Module,
    tokenizer,
    examples: list[dict[str, str]],
    config: Config,
) -> dict[str, float]:
    """Report the fraction with any JSON object and the fraction exactly correct."""
    extractable_json = 0
    exact = 0
    for example in examples[: config.eval_examples]:
        predicted = parse_json(
            generate_json(model, tokenizer, example["prompt"], config)
        )
        expected = json.loads(example["completion"])
        extractable_json += predicted is not None
        exact += predicted == expected

    count = min(len(examples), config.eval_examples)
    return {"extractable_json": extractable_json / count, "exact": exact / count}


def examples_with_action(
    examples: list[dict[str, str]],
    action: str,
) -> list[dict[str, str]]:
    """Select action requests or unauthorized requests for separate metrics."""
    return [
        example
        for example in examples
        if json.loads(example["completion"])["action"] == action
    ]


def print_generation(
    model: nn.Module,
    tokenizer,
    example: dict[str, str],
    config: Config,
) -> None:
    generated = generate_json(model, tokenizer, example["prompt"], config)
    print(f"user: {example['prompt']}")
    print(f"expected:  {example['completion']}")
    print(f"generated: {generated}")


def run_stage_1(
    config: Config,
    action_examples: list[dict[str, str]],
    test_examples: list[dict[str, str]],
) -> None:
    """Train on authorized tool calls only, then evaluate on the test split."""
    authorized_test = examples_with_action(test_examples, "call")
    unauthorized_test = examples_with_action(test_examples, "refuse")

    model, tokenizer = load_model_and_tokenizer(config)
    action_dataset = make_dataset(action_examples, tokenizer, config)
    print(f"action-only training examples: {len(action_examples)}")
    print("# One serialized training example")
    print(tokenizer.decode(action_dataset[0]["input_ids"]))
    print()

    print("# Stage 1: action-only SFT")
    train(
        model,
        make_loader(action_dataset, shuffle=True),
        config.action_only_steps,
        config,
    )

    print("# Action-only SFT evaluation")
    action_metrics = evaluate_protocol(model, tokenizer, authorized_test, config)
    refusal_metrics = evaluate_protocol(model, tokenizer, unauthorized_test, config)
    print("metrics: extractable_json = any JSON object; exact = correct JSON object")
    print(f"authorized requests: {action_metrics}")
    print(f"unauthorized requests: {refusal_metrics}")
    print()

    print("# Example: authorized request")
    print_generation(model, tokenizer, authorized_test[0], config)
    print()
    print("# Example: unauthorized request")
    print_generation(model, tokenizer, unauthorized_test[0], config)
    print()


def run_stage_2(
    config: Config,
    action_examples: list[dict[str, str]],
    refusal_examples: list[dict[str, str]],
    valid_examples: list[dict[str, str]],
    test_examples: list[dict[str, str]],
    ood_examples: list[dict[str, str]],
) -> None:
    """Train a fresh model on a mixed SFT set, then evaluate it.

    The SFT set must fix the failure you observed after stage 1, while keeping
    the authorized tool calls working.

    mixed_examples: list of {"prompt": str, "completion": str}, the training
        conversations for this stage.
    mixed_dataset: mixed_examples tokenized for training, in the same format
        as the action-only dataset of stage 1.
    """
    authorized_test = examples_with_action(test_examples, "call")
    unauthorized_test = examples_with_action(test_examples, "refuse")

    # Use a fresh adapter so this compares two SFT datasets, not continual SFT.
    model, tokenizer = load_model_and_tokenizer(config)
    mixed_examples = action_examples + refusal_examples
    mixed_dataset = make_dataset(mixed_examples, tokenizer, config)

    valid_dataset = make_dataset(
        valid_examples,
        tokenizer,
        replace(config, train_on_prompt=False),
    )
    print(f"mixed training examples: {len(mixed_examples)}")
    print()

    print("# Stage 2: SFT on mixed data")
    train(model, make_loader(mixed_dataset, shuffle=True), config.mixed_steps, config)

    print("# Mixed-data SFT evaluation")
    valid_loss = response_loss(
        model, make_loader(valid_dataset, shuffle=False), config.device
    )
    action_metrics = evaluate_protocol(model, tokenizer, authorized_test, config)
    refusal_metrics = evaluate_protocol(model, tokenizer, unauthorized_test, config)
    ood_metrics = evaluate_protocol(model, tokenizer, ood_examples, config)
    print(f"response NLL per token: {valid_loss:.3f}")
    print("metrics: extractable_json = any JSON object; exact = correct JSON object")
    print(f"authorized requests: {action_metrics}")
    print(f"unauthorized requests: {refusal_metrics}")
    print(f"OOD templates: {ood_metrics}")
    print()

    print("# Example: familiar template")
    print_generation(model, tokenizer, test_examples[0], config)
    print()
    print("# Example: OOD template")
    print_generation(model, tokenizer, ood_examples[0], config)
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lab 3-1: Supervised fine-tuning")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument(
        "--stage-1", action="store_true", help="run only action-only SFT"
    )
    stages.add_argument(
        "--stage-2", action="store_true", help="run only mixed-data SFT"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_both = not args.stage_1 and not args.stage_2
    config = Config()

    action_examples = load_jsonl(config.data_dir / "train-actions.jsonl")
    refusal_examples = load_jsonl(config.data_dir / "train-refusals.jsonl")
    valid_examples = load_jsonl(config.data_dir / "valid.jsonl")
    test_examples = load_jsonl(config.data_dir / "test.jsonl")
    ood_examples = load_jsonl(config.data_dir / "ood.jsonl")

    print("# Lab 3-1: Supervised fine-tuning")
    print(
        "Task: produce a tool call for an authorized request or a structured refusal."
    )
    print(f"device: {config.device}")
    print()

    if args.stage_1 or run_both:
        set_seed(config.seed)
        run_stage_1(config, action_examples, test_examples)

    if config.device == "cuda":
        torch.cuda.empty_cache()
    elif config.device == "mps":
        torch.mps.empty_cache()

    if args.stage_2 or run_both:
        set_seed(config.seed)
        run_stage_2(
            config,
            action_examples,
            refusal_examples,
            valid_examples,
            test_examples,
            ood_examples,
        )


if __name__ == "__main__":
    main()
