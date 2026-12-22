"""Lab 3-2: Direct preference optimization from fixed comparisons.

This lab starts from a supplied SmolLM2 SFT adapter. The adapter already continues IMDb reviews;
DPO uses fixed (prompt, chosen, rejected) records to make positive continuations relatively more likely
without fitting a reward model or generating new completions during training.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from peft import PeftModel
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

IGNORE_INDEX = -100


@dataclass
class Config:
    seed: int = 17
    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model_name: str = "HuggingFaceTB/SmolLM2-135M"
    judge_name: str = "siebert/sentiment-roberta-large-english"
    max_length: int = 256
    train_prompts: int = 96
    test_prompts: int = 32
    dpo_steps: int = 512
    learning_rate: float = 5e-5
    beta: float = 0.1
    print_every: int = 32
    diagnostic_steps: tuple[int, ...] = (64, 128)

    eval_examples: int = 64
    max_new_tokens: int = 48
    generation_examples_to_print: int = 3
    qualitative_examples: int = 5

    data_dir: Path = Path(__file__).parent / "lab-3-2-imdb-sentiment-data"
    checkpoint_dir: Path = Path(__file__).parent / "lab-3-2-smollm-imdb-sentiment-sft"
    pairs_path: Path = data_dir / "smollm_preference_pairs.jsonl"
    evaluation_seed: int = 10_017


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_jsonl(path: Path) -> list[dict]:
    """Load one fixed split supplied with the lab."""
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def split_preference_pairs(
    pairs: list[dict],
    config: Config,
) -> tuple[list[dict], list[dict]]:
    """Split by prompt so all six pairs from one prompt stay together."""
    prompts = sorted({pair["prompt"] for pair in pairs})
    random.Random(config.seed).shuffle(prompts)
    train_set = set(prompts[: config.train_prompts])
    test_set = set(
        prompts[config.train_prompts : config.train_prompts + config.test_prompts]
    )
    train_pairs = [pair for pair in pairs if pair["prompt"] in train_set]
    test_pairs = [pair for pair in pairs if pair["prompt"] in test_set]
    return train_pairs, test_pairs


def tokenize_completion(
    tokenizer,
    prompt: str,
    completion: str,
) -> dict[str, torch.Tensor]:
    """Tokenize one prompt & completion (so that only the completion is scored).

    Args:
        tokenizer: the Hugging Face tokenizer of the model.
        prompt: the start of a review.
        completion: a continuation of that review.

    Returns:
        {"input_ids": ..., "labels": ...}, two 1-D long tensors of the same length.
        input_ids holds the prompt's tokens followed by the completion's tokens,
        with the prompt and the completion each tokenized on its own and without special tokens.
        labels holds IGNORE_INDEX at every prompt position and the token id at every completion position.

    Example:
        tokenize_completion(tokenizer, "I love", "d it") ->
            {"input_ids": tensor([57, 2606, 84, 357]),
             "labels": tensor([-100, -100, 84, 357])}
        (tokenizing "I loved it" in one go gives [57, 5732, 357] instead).
    """
    # Tokenize separately (no merges across the boundary) and without special tokens.
    prompt_tokens = torch.tensor(
        tokenizer(prompt, add_special_tokens=False)["input_ids"], dtype=torch.long
    )
    completion_tokens = torch.tensor(
        tokenizer(completion, add_special_tokens=False)["input_ids"], dtype=torch.long
    )
    prompt_label_tokens = torch.full((len(prompt_tokens),), IGNORE_INDEX, dtype=torch.long)

    return {
        "input_ids": torch.cat([prompt_tokens, completion_tokens], dim=0),
        "labels": torch.cat([prompt_label_tokens, completion_tokens], dim=0)
    }


def tokenize_dpo_example(
    tokenizer,
    pair: dict,
    config: Config,
) -> dict[str, torch.Tensor]:
    """Tokenize both fixed completions in one preference pair.

    chosen and rejected are the outputs of tokenize_completion for the pair's
    prompt with its chosen and its rejected completion.
    """
    chosen = tokenize_completion(tokenizer, pair["prompt"], pair["chosen"])
    rejected = tokenize_completion(tokenizer, pair["prompt"], pair["rejected"])

    for tokenized in (chosen, rejected):
        if len(tokenized["input_ids"]) > config.max_length:
            raise ValueError("This lab's examples must fit within Config.max_length.")
    return {
        "chosen_input_ids": chosen["input_ids"],
        "chosen_labels": chosen["labels"],
        "rejected_input_ids": rejected["input_ids"],
        "rejected_labels": rejected["labels"],
    }


def make_dataset(
    pairs: list[dict],
    tokenizer,
    config: Config,
) -> list[dict[str, torch.Tensor]]:
    """Tokenize fixed preference pairs before the DPO loop begins."""
    return [tokenize_dpo_example(tokenizer, pair, config) for pair in pairs]


def make_loader(
    dataset: list[dict[str, torch.Tensor]],
    shuffle: bool,
) -> DataLoader:
    """Use batch size one so padding and collation are not part of this lab."""
    return DataLoader(dataset, batch_size=1, shuffle=shuffle)


def load_sft_models(config: Config) -> tuple[nn.Module, nn.Module, AutoTokenizer]:
    """Load the supplied SFT model twice: once to train with DPO, once as the reference.

    The SFT model is the base model config.model_name with the LoRA adapter
    saved in config.checkpoint_dir on top of it.

    Args:
        config: the lab configuration.

    Returns:
        (model, reference, tokenizer):
        model: the SFT model on config.device, whose adapter weights (and only
            them) are trainable.
        reference: a separate copy of the SFT model on config.device. It must
            remain frozen.
        tokenizer: the tokenizer of config.model_name.
    """
    base_model = AutoModelForCausalLM.from_pretrained(config.model_name)
    adapter_dir = config.checkpoint_dir

    model = PeftModel.from_pretrained(
        base_model,
        adapter_dir,
        is_trainable=True,
    ).to(config.device)

    ref_base_model = AutoModelForCausalLM.from_pretrained(config.model_name)
    reference = PeftModel.from_pretrained(
        ref_base_model,
        adapter_dir,
        is_trainable=False,
    ).to(config.device)
    reference.eval()
    reference.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    return (model, reference, tokenizer)

def completion_logprob(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Compute the log-probability the model assigns to each sequence's completion.

    Args:
        model: a causal LM. model(input_ids=...) returns an object whose
            .logits has shape (batch, seq_len, vocab_size). logits[b, t] is
            computed from tokens 0..t of sequence b.
        input_ids: token ids, shape (batch, seq_len).
        labels: shape (batch, seq_len), aligned with input_ids. Prompt
            positions hold IGNORE_INDEX; completion positions hold the token id.

    Returns:
        A (batch,) tensor: for each sequence, log p(completion | prompt) under
        the model, i.e. the sum over completion tokens of the log-probability
        of that token given all the tokens before it.

    Example:
        a sequence with prompt tokens [a, b] and completion tokens [c, d]
        -> log p(c | a, b) + log p(d | a, b, c).
        a sequence whose labels are all IGNORE_INDEX -> 0.
    """
    logits = model(input_ids).logits
    train_logits = logits[:, 0:-1, :] # B, [0:T-1], V
    train_labels = labels[:, 1:] # B, [1:T]

    B, T, V = train_logits.shape

    cross_entropy = F.cross_entropy(
        train_logits.flatten(0, 1),
        train_labels.flatten(),
        ignore_index=IGNORE_INDEX,
        reduction="none"

    ) * (-1) # -1 * cross prob = log prob

    return cross_entropy.view(B, T).sum(dim=1)


def dpo_logit(
    model_chosen_logps: torch.Tensor,
    model_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Compute the DPO logit z of each preference pair.

    z is beta times the reference-relative margin: how much more the model
    prefers the chosen completion over the rejected one (in log-probability)
    than the reference does. It is the argument of the sigmoid in the DPO loss
    (equation 7 of the DPO paper).

    Args:
        model_chosen_logps: (batch,) log-probabilities of the chosen
            completions under the trained model.
        model_rejected_logps: (batch,) log-probabilities of the rejected
            completions under the trained model.
        reference_chosen_logps: (batch,) the same for the chosen completions
            under the reference model.
        reference_rejected_logps: (batch,) the same for the rejected
            completions under the reference model.
        beta: the DPO temperature.

    Returns:
        A (batch,) tensor of DPO logits.
    """
    model_pref = model_chosen_logps - model_rejected_logps
    ref_pref = reference_chosen_logps - reference_rejected_logps
    advantage = model_pref - ref_pref
    return beta * advantage


def dpo_loss(dpo_logits: torch.Tensor) -> torch.Tensor:
    """Compute the DPO loss of a batch.

    Args:
        dpo_logits: (batch,) DPO logits z, as returned by dpo_logit.

    Returns:
        A scalar tensor, which is the mean over the batch of losses.
    """
    z = dpo_logits
    log_sig_z = (-1) * F.logsigmoid(z)
    return log_sig_z.mean()


def dpo_train_step(
    model: nn.Module,
    reference: nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    config: Config,
) -> dict[str, torch.Tensor]:
    """Run one DPO update on one batch of preference pairs.

    Args:
        model: the trainable causal LM. model(input_ids=...) returns an object
            whose .logits has shape (batch, seq_len, vocab_size).
        reference: the frozen reference model, with the same interface.
        batch: {"chosen_input_ids", "chosen_labels", "rejected_input_ids",
            "rejected_labels"}, each a (batch, seq_len) long tensor, as
            produced by make_dataset and make_loader.
        optimizer: the optimizer over the trainable parameters of model.
        config: the lab configuration (config.device, config.beta).

    Returns:
        {"loss": the batch's DPO loss before the update, a detached scalar
        tensor, "dpo_logits": the batch's DPO logits before the update, a
        detached (batch,) tensor}. The model is left in training mode and its
        parameters are updated by exactly one optimizer step computed from this
        batch alone. The reference does not change.
    """
    model.train()
    optimizer.zero_grad()
    batch["chosen_input_ids"] = batch["chosen_input_ids"].to(device=config.device)
    batch["chosen_labels"] = batch["chosen_labels"].to(device=config.device)
    batch["rejected_input_ids"] = batch["rejected_input_ids"].to(device=config.device)
    batch["rejected_labels"] = batch["rejected_labels"].to(device=config.device)

    model_chosen_logps = completion_logprob(
        model,
        batch["chosen_input_ids"],
        batch["chosen_labels"]
    )

    model_rejected_logps = completion_logprob(
        model,
        batch["rejected_input_ids"],
        batch["rejected_labels"]
    )

    with torch.no_grad():
        ref_chosen_logps = completion_logprob(
            reference,
            batch["chosen_input_ids"],
            batch["chosen_labels"]
        )

        ref_rejected_logps = completion_logprob(
            reference,
            batch["rejected_input_ids"],
            batch["rejected_labels"]
        )

    dpo_logits = dpo_logit(
        model_chosen_logps,
        model_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
        beta=config.beta
    )

    loss = dpo_loss(dpo_logits)

    loss.backward()
    optimizer.step()

    return {
        "loss": loss.detach(),
        "dpo_logits": dpo_logits.detach()
    }


def score_pair(
    model: nn.Module,
    reference: nn.Module,
    pair: dict,
    tokenizer,
    config: Config,
) -> tuple[float, float]:
    """Return one pair's DPO logit and adaptive update weight.

    Args:
        model: the trained causal LM.
        reference: the frozen reference model.
        pair: {"prompt": str, "chosen": str, "rejected": str}, one record of
            the preference data.
        tokenizer: the tokenizer of both models.
        config: the lab configuration (config.device, config.beta,
            config.max_length).

    Returns:
        (z, weight) as Python floats. z is the pair's DPO logit. weight is
        sigmoid(-z), the factor by which DPO scales this pair's gradient (see
        "What does the DPO update do?" in section 4 of the DPO paper).

    Example:
        score_pair(model, model, pair, tokenizer, config) -> (0.0, 0.5)
        with the TinyLM and PAIR of test_3_2.py, score_pair(TinyLM(49152, 1),
        TinyLM(49152, 2), PAIR, tokenizer, config) -> (0.0154..., 0.4961...)
    """
    tokenized = tokenize_dpo_example(tokenizer, pair, config)
    moved = {key: value.unsqueeze(0).to(config.device) for key, value in tokenized.items()}

    with torch.no_grad():
        model_chosen_logps = completion_logprob(
            model,
            moved["chosen_input_ids"],
            moved["chosen_labels"])
        
        model_rejected_logps = completion_logprob(
            model,
            moved["rejected_input_ids"],
            moved["rejected_labels"])
    
        ref_chosen_logps = completion_logprob(
            reference,
            moved["chosen_input_ids"],
            moved["chosen_labels"]
            )
        ref_rejected_logps = completion_logprob(
            reference,
            moved["rejected_input_ids"],
            moved["rejected_labels"])

    dpo_logits = dpo_logit(
        model_chosen_logps,
        model_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
        beta=config.beta)
    
    weight = torch.sigmoid(-dpo_logits)

    return dpo_logits.item(), weight.item()


@torch.no_grad()
def show_dpo_diagnostics(
    model: nn.Module,
    reference: nn.Module,
    pairs: list[dict],
    tokenizer,
    config: Config,
    step: int,
) -> None:
    """Print fixed pairs with the largest, near-zero, and smallest DPO logits."""
    model.eval()
    scores = [score_pair(model, reference, pair, tokenizer, config) for pair in pairs]
    logits = torch.tensor([score[0] for score in scores])
    print(f"# DPO diagnostics at step {step}")
    indices = {
        "largest z (least DPO pressure)": logits.argmax().item(),
        "near z = 0": logits.abs().argmin().item(),
        "smallest z (most DPO pressure)": logits.argmin().item(),
    }
    for name, index in indices.items():
        pair = pairs[index]
        logit, weight = scores[index]
        print(f"    {name} fixed pair")
        print(f"        prompt:   {pair['prompt']}")
        print(f"        chosen:   {pair['chosen']}")
        print(f"        rejected: {pair['rejected']}")
        print(f"        z:        {logit:+.2f}")
        print(f"        sigma(-z): {weight:.2f}")
        print()


def train_dpo(
    model: nn.Module,
    reference: nn.Module,
    loader: DataLoader,
    diagnostic_pairs: list[dict],
    tokenizer,
    config: Config,
) -> None:
    """Train the model on fixed preference pairs; the reference never updates."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    batches: Iterator[dict[str, torch.Tensor]] = iter(loader)
    recent_losses = []

    for step in range(1, config.dpo_steps + 1):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)

        metrics = dpo_train_step(model, reference, batch, optimizer, config)
        recent_losses.append(metrics["loss"].item())
        if step % config.print_every == 0:
            mean_loss = sum(recent_losses) / len(recent_losses)
            print(f"step {step:>3}: DPO loss {mean_loss:.3f}")
            recent_losses = []
        if step in config.diagnostic_steps:
            show_dpo_diagnostics(
                model,
                reference,
                diagnostic_pairs,
                tokenizer,
                config,
                step,
            )


@torch.no_grad()
def evaluate_pairwise_preferences(
    model: nn.Module,
    pairs: list[dict],
    tokenizer,
    config: Config,
) -> dict[str, float]:
    """Report whether the model ranks chosen completions above rejected ones."""
    model.eval()
    margins = []
    for pair in pairs:
        example = tokenize_dpo_example(tokenizer, pair, config)
        chosen = completion_logprob(
            model,
            example["chosen_input_ids"].unsqueeze(0).to(config.device),
            example["chosen_labels"].unsqueeze(0).to(config.device),
        )
        rejected = completion_logprob(
            model,
            example["rejected_input_ids"].unsqueeze(0).to(config.device),
            example["rejected_labels"].unsqueeze(0).to(config.device),
        )
        margins.append((chosen - rejected).item())
    return {
        "pairwise_accuracy": sum(margin > 0 for margin in margins) / len(margins),
        "mean_margin": sum(margins) / len(margins),
    }


def load_sentiment_judge(config: Config):
    """Load the external evaluator; it is never used for DPO training."""
    tokenizer = AutoTokenizer.from_pretrained(config.judge_name)
    judge = AutoModelForSequenceClassification.from_pretrained(config.judge_name)
    return judge.to(config.device).eval(), tokenizer


@torch.no_grad()
def generate_completions(
    model: nn.Module,
    tokenizer,
    prompts: list[dict[str, str]],
    config: Config,
) -> list[str]:
    """Sample one completion per prompt from a fixed evaluation seed."""
    # Use the same seed for every model so their samples are comparable. This
    # is evaluation only; main resets the training seed again before
    # constructing the DPO loader.
    set_seed(config.evaluation_seed)
    model.eval()
    model.config.use_cache = True
    completions = []
    for example in prompts:
        input_ids = tokenizer(
            example["prompt"],
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids.to(config.device)
        generated = model.generate(
            input_ids,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            max_new_tokens=config.max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_ids = generated[0, input_ids.size(1) :]
        completions.append(tokenizer.decode(new_ids, skip_special_tokens=True))
    model.config.use_cache = False
    return completions


@torch.no_grad()
def evaluate_generated_sentiment(
    model: nn.Module,
    tokenizer,
    prompts: list[dict[str, str]],
    judge: nn.Module,
    judge_tokenizer,
    config: Config,
) -> dict[str, float]:
    """Generate on new prompts, then score them with the external evaluator."""
    completions = generate_completions(
        model, tokenizer, prompts[: config.eval_examples], config
    )

    texts = [
        example["prompt"] + completion
        for example, completion in zip(prompts, completions)
    ]
    batch = judge_tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(config.device)
    positive_id = next(
        index
        for index, label in judge.config.id2label.items()
        if label.upper() == "POSITIVE"
    )
    positive_probabilities = torch.softmax(judge(**batch).logits, dim=-1)[
        :, positive_id
    ]
    if config.generation_examples_to_print:
        print("generated examples (new prompts; external sentiment judge):")
        for index in range(min(config.generation_examples_to_print, len(completions))):
            print(f"prompt:     {prompts[index]['prompt']}")
            print(f"completion: {completions[index]}")
            print(f"positive:   {positive_probabilities[index].item():.3f}")
            print()
    return {
        "mean_positive_probability": positive_probabilities.mean().item(),
        "positive_rate": (positive_probabilities > 0.5).float().mean().item(),
    }


def show_generations(
    model: nn.Module,
    reference: nn.Module,
    tokenizer,
    prompts: list[dict[str, str]],
    config: Config,
) -> None:
    """Print SFT (reference) and DPO completions side by side for a few prompts."""
    sft_completions = generate_completions(reference, tokenizer, prompts, config)
    dpo_completions = generate_completions(model, tokenizer, prompts, config)
    for example, sft_completion, dpo_completion in zip(
        prompts, sft_completions, dpo_completions
    ):
        print(f"prompt: {example['prompt']}")
        print(f"SFT:    {sft_completion}")
        print(f"DPO:    {dpo_completion}")
        print()


def evaluate_model(
    model: nn.Module,
    tokenizer,
    test_pairs: list[dict],
    generation_prompts: list[dict[str, str]],
    judge: nn.Module,
    judge_tokenizer,
    config: Config,
) -> None:
    """Print pairwise preference metrics and external sentiment of generations."""
    print(
        f"fixed pairs: {evaluate_pairwise_preferences(model, test_pairs, tokenizer, config)}"
    )
    generated_metrics = evaluate_generated_sentiment(
        model,
        tokenizer,
        generation_prompts,
        judge,
        judge_tokenizer,
        config,
    )
    print(f"external sentiment: {generated_metrics}")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lab 3-2: Direct preference optimization"
    )
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument(
        "--stage-0", action="store_true", help="only evaluate the SFT model"
    )
    stages.add_argument(
        "--stage-1", action="store_true", help="only train with DPO and evaluate"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_both = not args.stage_0 and not args.stage_1
    config = Config()
    set_seed(config.seed)

    print("# Lab 3-2: Direct preference optimization")
    print("Task: make positive review continuations relatively more likely.")
    print(
        "Training data: fixed chosen/rejected preference pairs; no generation during training."
    )
    print()

    pairs = load_jsonl(config.pairs_path)
    train_pairs, test_pairs = split_preference_pairs(pairs, config)
    generation_prompts = load_jsonl(config.data_dir / "eval_prompts.jsonl")

    print("# Data")
    print(f"device: {config.device}")
    print(f"train preference pairs: {len(train_pairs)}")
    print(f"held-out preference pairs: {len(test_pairs)}")
    print()

    print("# One fixed preference pair")
    print(f"prompt:   {train_pairs[0]['prompt']}")
    print(f"chosen:   {train_pairs[0]['chosen']}")
    print(f"rejected: {train_pairs[0]['rejected']}")
    print()

    model, reference, tokenizer = load_sft_models(config)
    assert any(parameter.requires_grad for parameter in model.parameters())
    assert not any(parameter.requires_grad for parameter in reference.parameters())
    print("# Two copies of the supplied SFT adapter")
    print("model: trainable")
    print("reference: frozen")
    print("scoring: model and reference are scored live; only the model updates")
    print()

    train_dataset = make_dataset(train_pairs, tokenizer, config)

    judge, judge_tokenizer = load_sentiment_judge(config)

    if args.stage_0 or run_both:
        print("# Stage 0: evaluation before DPO")
        evaluate_model(
            model,
            tokenizer,
            test_pairs,
            generation_prompts,
            judge,
            judge_tokenizer,
            config,
        )

    if args.stage_1 or run_both:
        print("# Stage 1: DPO on fixed preference pairs")
        set_seed(config.seed)
        diagnostic_pairs = train_pairs[: min(12, len(train_pairs))]
        show_dpo_diagnostics(
            model,
            reference,
            diagnostic_pairs,
            tokenizer,
            config,
            step=0,
        )
        train_dpo(
            model,
            reference,
            make_loader(train_dataset, shuffle=True),
            diagnostic_pairs,
            tokenizer,
            config,
        )
        print()

        print("# After DPO")
        show_dpo_diagnostics(
            model,
            reference,
            diagnostic_pairs,
            tokenizer,
            config,
            step=config.dpo_steps,
        )
        evaluate_model(
            model,
            tokenizer,
            test_pairs,
            generation_prompts,
            judge,
            judge_tokenizer,
            config,
        )

        print("# Qualitative check: SFT vs. DPO completions on unseen prompts")
        qualitative_prompts = generation_prompts[
            config.eval_examples : config.eval_examples + config.qualitative_examples
        ]
        show_generations(model, reference, tokenizer, qualitative_prompts, config)


if __name__ == "__main__":
    main()
