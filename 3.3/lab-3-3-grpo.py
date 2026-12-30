"""Lab 3-3: Online reinforcement learning with GRPO.

This lab starts from a pretrained base model (not from an SFT model) and trains
it on GSM8K math questions with an automatic, exact-answer reward. At every
update, the current model samples several new solutions (rollouts) for each
question. The rewards are normalized within each question's group of rollouts,
and the model is updated toward the relatively better rollouts.

The goal is to make the mechanics of online RL tangible, not to obtain a
state-of-the-art GSM8K score. This implementation makes one update per batch
of rollouts, so it uses a simplified on-policy GRPO objective instead of the
clipped-ratio objective of the GRPO paper.
"""

from __future__ import annotations

import gc
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Config:
    seed: int = 17
    # Keep train/test slices fixed when comparing sampling seeds.
    data_seed: int | None = None
    run_name: str = "lab-3-3-qwen-gsm8k-grpo"
    output_root: Path = Path(__file__).parents[1] / "checkpoints"
    model_name: str = "Qwen/Qwen3-0.6B-Base"
    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    # The two demonstrations and answer protocol match Lab 2-5's Qwen3 GSM8K
    # evaluation, which gives the base model useful correct rollout candidates.
    num_demonstrations: int = 2
    train_examples: int = 1_024
    evaluation_examples: int = 256
    evaluation_batch_size: int = 4

    prompts_per_update: int = 4
    group_size: int = 8
    updates: int = 100
    max_new_tokens: int = 192
    temperature: float = 0.8
    top_p: float = 0.95

    learning_rate: float = 1e-5
    lora_rank: int = 16
    evaluate_every: int = 10
    print_every: int = 10

    @classmethod
    def smoke(cls) -> "Config":
        """A quick end-to-end check before spending time on the full run."""
        return cls(
            run_name="lab-3-3-qwen-gsm8k-grpo-smoke",
            train_examples=32,
            evaluation_examples=16,
            prompts_per_update=2,
            group_size=4,
            updates=5,
            max_new_tokens=96,
            evaluate_every=5,
            print_every=1,
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_accelerator_cache(device: str) -> None:
    """Release cached generation/training buffers between alternating phases."""
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def final_gsm8k_number(answer: str) -> str:
    """Extract the reference answer after GSM8K's ``####`` delimiter."""
    match = re.search(r"####\s*([\d,.-]+)", answer)
    if match is None:
        raise ValueError(f"GSM8K answer has no final-number delimiter: {answer!r}")
    return match.group(1).replace(",", "")


def final_number_from_completion(completion: str) -> str | None:
    """Parse the final answer of a completion: the number after its last ``####``.

    Commas, dollar signs and a trailing period are removed from the number.
    A completion without a ``#### <number>`` final answer gives None.

    Example:
        final_number_from_completion("work\\n#### 1,234.") -> "1234"
        final_number_from_completion("The answer is 7.") -> None
    """
    tagged = re.findall(r"####\s*(-?[$0-9.,]+)", completion)
    if tagged:
        return tagged[-1].replace("$", "").replace(",", "").rstrip(".")
    return None


def gsm8k_prompt(demonstrations: list[dict[str, str]], question: str) -> str:
    """Use worked examples, then request an explicitly parseable final answer."""
    prompt = ""
    for example in demonstrations:
        prompt += f"Question: {example['question']}\nAnswer: {example['answer']}\n\n"
    return (
        prompt
        + f"Question: {question}\n"
        + "Answer: Let's think step by step. End with #### followed by only the final number.\n"
    )


def load_gsm8k(
    config: Config,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Load fixed demonstrations, a shuffled training slice, and a test slice."""
    dataset = load_dataset("openai/gsm8k", "main")
    train_rows = list(dataset["train"])
    test_rows = list(dataset["test"])
    rng = random.Random(config.seed if config.data_seed is None else config.data_seed)
    demo_indices = rng.sample(range(len(train_rows)), config.num_demonstrations)
    demonstrations = [train_rows[index] for index in demo_indices]
    demo_index_set = set(demo_indices)
    remaining_train = [
        row for index, row in enumerate(train_rows) if index not in demo_index_set
    ]
    rng.shuffle(remaining_train)
    rng.shuffle(test_rows)
    return (
        demonstrations,
        remaining_train[: config.train_examples],
        test_rows[: config.evaluation_examples],
    )


def load_model(config: Config):
    """Load a base Qwen model and restrict training to a small LoRA adapter."""
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if config.device in {"cuda", "mps"} else torch.float32
    model = AutoModelForCausalLM.from_pretrained(config.model_name, dtype=dtype)
    model.config.use_cache = False
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_rank,
        lora_alpha=config.lora_rank,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config).to(config.device)
    model.print_trainable_parameters()
    return model, tokenizer


def sample_rollouts(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    config: Config,
) -> list[str]:
    """Sample `config.group_size` completions from the current model for every prompt in `prompts`.

    Args:
        model: the causal LM being trained (a Hugging Face model, so it has
            model.generate).
        tokenizer: the tokenizer of the model.
        prompts: the prompts of this batch.
        config: the lab configuration. config.group_size is the number of
            completions per prompt. config.temperature, config.top_p and
            config.max_new_tokens are the sampling settings. config.device is
            the device of the model.

    Returns:
        A list of len(prompts) * config.group_size strings. The first
        config.group_size strings are completions of prompts[0], the next
        config.group_size strings are completions of prompts[1], and so on.
        Each string holds only the newly generated text: no prompt text and no
        special tokens.

    Example:
        prompts=["Question: A", "Question: B"] with config.group_size=2
        -> [completion 1 of A, completion 2 of A,
            completion 1 of B, completion 2 of B]
    """
    model.eval()
    tokenizer.padding_side = "left"
    with torch.inference_mode():
        inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(config.device)
        generated = model.generate(
            **inputs,
            do_sample=True,
            temperature=config.temperature,
            top_p=config.top_p,
            max_new_tokens=config.max_new_tokens,
            num_return_sequences=config.group_size,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    return tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def compute_rewards(
    completions: list[str],
    answers: list[str],
) -> tuple[torch.Tensor, list[str | None]]:
    """Give every completion a binary reward for its final answer.

    Args:
        completions: the sampled completions.
        answers: the correct final answer of each completion's question, as a
            string such as "1234". answers[i] belongs to completions[i].

    Returns:
        (rewards, parsed):
        rewards: a (len(completions),) float32 tensor. rewards[i] is 1.0 if the
            final answer of completions[i] equals answers[i], and 0.0
            otherwise (also when completions[i] has no final answer).
        parsed: a list with the final answer of each completion, as a string
            such as "1234", or None when the completion has no final answer.

    Example:
        compute_rewards(["... #### 1,234.", "The answer is 7."], ["1234", "7"])
        -> (tensor([1., 0.]), ["1234", None])
    """
    completions_answers = [final_number_from_completion(completion) for completion in completions]
    rewards = torch.tensor([i==j for i,j in zip(answers, completions_answers)], dtype=torch.float32)
    return rewards, completions_answers

def group_normalized_advantages(
    rewards: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Turn the rewards of rollouts into GRPO advantages.

    The rollouts come in groups: each group holds the group_size consecutive
    rollouts of one prompt. The advantage of a rollout is

        (its reward - the mean reward of its group) / (the std of its group + 1e-4)

    Args:
        rewards: a (num_prompts * group_size,) float tensor of rewards.
            rewards[i * group_size : (i + 1) * group_size] are the rewards of
            the rollouts of prompt i.
        group_size: the number of rollouts per prompt.

    Returns:
        A (num_prompts * group_size,) float tensor of advantages, in the same order as rewards.

    Raises:
        ValueError if rewards is not 1-D, or if its length is not a multiple of group_size.

    Example:
        group_normalized_advantages(torch.tensor([0., 1., 1., 1.]), 2)
        -> tensor([-0.9998,  0.9998,  0.0000,  0.0000])
    """
    if rewards.ndim != 1 or rewards.numel() % group_size:
        raise ValueError("Rewards must be a flat whole number of prompt groups.")
    rewards_by_group = rewards.view(-1, group_size) # prompts, group_size
    means = rewards_by_group.mean(dim=1, keepdim=True)
    std = rewards_by_group.std(dim=1, keepdim=True, correction=0)
    advantages = ( (rewards_by_group - means) / (std + 1e-4) ).view(-1)
    return advantages


def completion_mean_logprob(
    model: nn.Module,
    tokenizer,
    prompt: str,
    completion: str,
    config: Config,
) -> torch.Tensor:
    """Compute the mean log-probability the model gives to one completion.

    This function scores one (prompt, completion) pair at a time, so that
    grpo_train_step can backpropagate one rollout at a time and save memory.

    Args:
        model: a causal LM. model(input_ids=...) returns an object whose
            .logits has shape (1, seq_len, vocab_size).
        tokenizer: the tokenizer of the model.
        prompt: the prompt that the completion was sampled for.
        completion: the sampled completion (without the prompt).
        config: the lab configuration (config.device is the device of the
            model).

    Returns:
        A scalar tensor which is the mean (over the tokens of the completion),
        of the log-probability of each completion token given all the tokens before it.

        The token sequence is the prompt's tokens followed by the completion's tokens,
        where the prompt and the completion are each tokenized on their own, without special tokens.

        An edge case of an empty completion should be scored as if it contains
        a single tokenizer.eos_token_id token.

    Example:
        prompt tokens [a, b] and completion tokens [c, d] -> (log p(c | a, b) + log p(d | a, b, c)) / 2
    """
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"] or [tokenizer.eos_token_id]
    input_ids = torch.tensor([prompt_ids + completion_ids], device=config.device)
    completion_logits = model(input_ids=input_ids).logits[0, len(prompt_ids) - 1: -1]
    targets = torch.tensor(completion_ids, device=config.device)
    token_logprobs = F.log_softmax(completion_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_logprobs.mean()


def grpo_train_step(
    model: nn.Module,
    tokenizer,
    prompt_groups: list[str],
    answer_groups: list[str],
    optimizer: torch.optim.Optimizer,
    config: Config,
) -> dict[str, object]:
    """Run one GRPO update: sample rollouts, score them, and update the model once.

    Args:
        model: the causal LM being trained.
        tokenizer: the tokenizer of the model.
        prompt_groups: the prompts of this update. Each prompt gets
            config.group_size rollouts (one group).
        answer_groups: the correct final answer of each prompt, as a string
            such as "1234". answer_groups[i] belongs to prompt_groups[i].
        optimizer: the optimizer over the trainable parameters of model.
        config: the lab configuration (config.group_size, config.device and
            the sampling settings).

    Returns:
        A dict with the diagnostics of this update, all computed before the
        update:
        "loss": the GRPO loss of all the rollouts (see the README), a float.
        "reward": the mean reward over all the rollouts, a float.
        "format_rate": the fraction of rollouts that have a final answer.
        "advantages", "rewards": lists of floats, one per rollout.
        "completions": the sampled completions, one per rollout.
        "parsed": the final answer of each completion (None if it has none).
        The parameters of model change by exactly one optimizer step. They do
        not change if every rollout has a zero advantage.
    """
    rollout_prompts = [
        prompt for prompt in prompt_groups for _ in range(config.group_size)
    ]
    rollout_answers = [
        answer for answer in answer_groups for _ in range(config.group_size)
    ]


    completions = sample_rollouts(model, tokenizer, prompt_groups, config)
    rewards, parsed = compute_rewards(completions, rollout_answers)
    advantages = group_normalized_advantages(rewards, config.group_size)

    optimizer.zero_grad()
    loss_value = 0.0
    nonzero_advantages = 0  # Count of rollouts with nonzero advantage, for diagnostics.
    for prompt, completion, advantage in zip(rollout_prompts, completions, advantages):
        if advantage == 0.0:
            continue

        else:
            sequence_logprob = completion_mean_logprob(model, tokenizer, prompt, completion, config)
            rollout_loss = - advantage * sequence_logprob / (config.group_size * len(prompt_groups))

            loss_value += rollout_loss.item()
            rollout_loss.backward()
            nonzero_advantages += 1

    if nonzero_advantages:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    format_rate = sum(value is not None for value in parsed) / len(parsed)
    return {
        "loss": loss_value,
        "reward": float(rewards.mean()),
        "format_rate": format_rate,
        "advantages": advantages.tolist(),
        "rewards": rewards.tolist(),
        "completions": completions,
        "parsed": parsed,
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    tokenizer,
    rows: list[dict[str, str]],
    demonstrations: list[dict[str, str]],
    config: Config,
) -> dict[str, float]:
    """Greedily score exact final answers on held-out GSM8K questions."""
    model.eval()
    correct = 0
    formatted = 0
    tokenizer.padding_side = "left"
    for start in range(0, len(rows), config.evaluation_batch_size):
        batch = rows[start : start + config.evaluation_batch_size]
        prompts = [gsm8k_prompt(demonstrations, row["question"]) for row in batch]
        encoded = tokenizer(
            prompts,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        ).to(config.device)
        generated = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=config.max_new_tokens,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        prompt_width = encoded.input_ids.shape[1]
        for row, tokens in zip(batch, generated):
            completion = tokenizer.decode(
                tokens[prompt_width:], skip_special_tokens=True
            )
            prediction = final_number_from_completion(completion)
            formatted += prediction is not None
            correct += prediction == final_gsm8k_number(row["answer"])
        del generated, encoded
        clear_accelerator_cache(config.device)
    return {"accuracy": correct / len(rows), "format_rate": formatted / len(rows)}


def print_rollout_group(
    rows: list[dict[str, str]],
    diagnostics: dict[str, object],
    config: Config,
) -> None:
    """Show one group so reward normalization is tangible rather than hidden."""
    print(f"\nPrompt: {rows[0]['question']}")
    print(f"Target: {final_gsm8k_number(rows[0]['answer'])}")
    for index in range(config.group_size):
        completion = diagnostics["completions"][index].replace("\n", " ")
        preview = completion[:180] + ("..." if len(completion) > 180 else "")
        print(
            f"  rollout {index}: reward={diagnostics['rewards'][index]:.0f} "
            f"advantage={diagnostics['advantages'][index]:+.2f} "
            f"parsed={diagnostics['parsed'][index]!r}\n"
            f"    {preview}"
        )


def train_grpo(
    model: nn.Module,
    tokenizer,
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    demonstrations: list[dict[str, str]],
    config: Config,
) -> list[dict[str, float | int]]:
    """Repeatedly collect fresh rollouts and make one GRPO update per batch."""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=0.0,
    )
    baseline = evaluate(model, tokenizer, test_rows, demonstrations, config)
    print(
        f"baseline: accuracy={baseline['accuracy']:.1%}; "
        f"parse={baseline['format_rate']:.1%}"
    )

    rng = random.Random(config.seed + 1)
    evaluations: list[dict[str, float | int]] = [{"step": 0, **baseline}]
    for step in range(1, config.updates + 1):
        selected = rng.sample(train_rows, config.prompts_per_update)
        prompts = [gsm8k_prompt(demonstrations, row["question"]) for row in selected]
        answers = [final_gsm8k_number(row["answer"]) for row in selected]
        diagnostics = grpo_train_step(
            model,
            tokenizer,
            prompts,
            answers,
            optimizer,
            config,
        )
        if step == 1 or step % config.print_every == 0:
            print(
                f"step {step:03d}: loss={diagnostics['loss']:.4f} "
                f"reward={diagnostics['reward']:.1%} "
                f"parse={diagnostics['format_rate']:.1%}"
            )
            print_rollout_group(selected, diagnostics, config)
        if step % config.evaluate_every == 0 or step == config.updates:
            result = evaluate(model, tokenizer, test_rows, demonstrations, config)
            evaluations.append({"step": step, **result})
            print(
                f"  held-out: accuracy={result['accuracy']:.1%}; "
                f"parse={result['format_rate']:.1%}"
            )
    return evaluations


def save_run(
    model: nn.Module,
    tokenizer,
    config: Config,
    evaluations: list[dict[str, float | int]],
) -> dict[str, object]:
    """Save the trained LoRA adapter and the compact record of this run."""
    run_dir = config.output_root / config.run_name
    model.save_pretrained(run_dir / "final_adapter")
    tokenizer.save_pretrained(run_dir / "final_adapter")
    summary = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in config.__dict__.items()
        },
        "evaluations": evaluations,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def manual_calculate_grpo_advantage() -> list[float]:
    """Calculate by hand the GRPO advantages of the rollouts in `rewards`.

    Work the answer out by hand and write it down as literal numbers.
    `rewards` holds the rewards of two prompts, with `group_size` rollouts per
    prompt: the first three rewards belong to the first prompt and the last
    three rewards belong to the second prompt.
    Ignore the 1e-4 epsilon: its effect is smaller than the rounding.

    Returns:
        The advantages of the six rollouts, in the order of `rewards`, each
        rounded to two decimal places.

    Example:
        for rewards = [1.0, 0.0] and group_size = 2, the answer is
            [1.0, -1.0]
    """
    group_size = 3
    rewards = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    means = [1 / 3, 2 / 3]
    std = [0.4714, 0.4714]
    epsilon = 1e-4
    manual_advantages = [-0.71, 1.41, -0.71, -1.41, 0.71, 0.71]
    return manual_advantages


def main() -> None:
    config = Config()
    set_seed(config.seed)

    print("# Lab 3-3: Online RL with GRPO")
    print("Task: solve arithmetic questions and receive exact-answer rewards.")
    print("Training data: fresh (on-policy) rollouts of the current model.")
    print()

    print("# Manual group-normalized advantage check")
    rewards = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    manual_advantages = manual_calculate_grpo_advantage()
    advantages = group_normalized_advantages(rewards, group_size=3)
    print(f"manual advantages:   {manual_advantages}")
    print(f"computed advantages: {[round(value, 2) for value in advantages.tolist()]}")
    print()

    demonstrations, train_rows, test_rows = load_gsm8k(config)
    print("# Data")
    print(f"device: {config.device}")
    print(f"training questions: {len(train_rows)}")
    print(f"held-out questions: {len(test_rows)}")
    print(f"rollouts per question: {config.group_size}")
    print()

    print("# One prompt and its target")
    print(f"question: {train_rows[0]['question']}")
    print(f"target:   {final_gsm8k_number(train_rows[0]['answer'])}")
    print()

    model, tokenizer = load_model(config)
    run_dir = config.output_root / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    # Save both endpoints so the same prompts can be traced before and after RL.
    model.save_pretrained(run_dir / "initial_adapter")
    tokenizer.save_pretrained(run_dir / "initial_adapter")

    evaluations = train_grpo(
        model,
        tokenizer,
        train_rows,
        test_rows,
        demonstrations,
        config,
    )
    summary = save_run(model, tokenizer, config, evaluations)
    final = evaluations[-1]
    print()

    print("# After GRPO")
    print(
        f"held-out accuracy: {final['accuracy']:.1%}; "
        f"parse rate: {final['format_rate']:.1%}"
    )
    return summary


if __name__ == "__main__":
    main()
