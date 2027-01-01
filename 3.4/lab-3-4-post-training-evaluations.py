"""Lab 3-4: Evaluating post-trained models.

Stage 1 (--stage1) compares greedy decoding with sampling and majority voting on GSM8K.
Stage 2 (--stage2) compares the pass@K of a base model and its RL-trained version on Minerva Math,
using the rollouts in minerva_7b_crossover_bundle.zip. With no flags, both stages run.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import gzip
import io
import json
import math
from pathlib import Path
import random
import re
import time
from zipfile import ZipFile

from datasets import load_dataset
import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

MINERVA_DIR = "minerva_7b_crossover_bundle"
MINERVA_BUNDLE = Path(__file__).resolve().parent / f"{MINERVA_DIR}.zip"
MINERVA_FILES = (
    "Qwen2.5-7B_minerva_N256.jsonl.gz",
    "Qwen-2.5-7B-SimpleRL-Zoo_minerva_N256.jsonl.gz",
)


@dataclass
class Config:
    model_name: str = "hkust-nlp/Qwen-2.5-0.5B-SimpleRL-Zoo"
    model_revision: str = "e89bce4a3950a6224417f23b57bd66578e27fbed"
    seed: int = 17
    gsm8k_examples: int = 32
    batch_size: int = 8
    max_new_tokens: int = 512
    figure_path: Path = Path("lab-3-4-minerva-pass-at-k.png")
    histogram_path: Path = Path("lab-3-4-minerva-success-counts.png")


@dataclass
class Completion:
    text: str
    answer: Decimal | None
    strict_answer: Decimal | None
    tokens: int
    hit_cap: bool


# Supplied GSM8K prompts and generation


def load_gsm8k_slice(config: Config):
    dataset = load_dataset("openai/gsm8k", "main")
    train, test = dataset["train"], dataset["test"]
    # The data seed stays fixed while the generation seed is configurable.
    rng = random.Random(20261027)
    train_ids = list(range(len(train)))
    rng.shuffle(train_ids)
    demonstrations = [train[idx] for idx in train_ids[:2]]
    test_ids = list(range(len(test)))
    random.Random(20261027).shuffle(test_ids)
    questions = {}
    for idx in test_ids[: config.gsm8k_examples]:
        example = test[idx]
        gold = parse_number(example["answer"].rsplit("####", 1)[1].strip())
        questions[idx] = (example["question"], gold)
    return questions, demonstrations


def gsm8k_prompt(demonstrations, question: str) -> str:
    examples = "".join(
        f"Question: {ex['question']}\nAnswer: {ex['answer']}\n\n"
        for ex in demonstrations
    )
    return examples + (
        f"Question: {question}\n"
        "Answer: Let's think step by step. End with #### followed by only the final number.\n"
    )


NUMBER = r"[+-]?\$?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
MARKED_ANSWER = re.compile(rf"####[ \t]*({NUMBER})[. \t]*(?:\n|$)")
BOXED_ANSWER = re.compile(rf"\\boxed\{{\s*({NUMBER})\s*\}}")
PROSE_ANSWER = re.compile(
    rf"\b(?:final\s+)?answer\s*(?:is\s*:?|:)\s*\**\s*({NUMBER})"
    r"(?=\s|[.)*$]|$)(?![.,][0-9])",
    re.I,
)
STOP_STRINGS = ["\nQuestion:", "\nYou are an AI assistant", "Human:", "\nUser:"]
# At generation time, require a newline after #### so we don't stop on the
# first digit of a multi-digit answer. A closed box is already complete.
FINAL_ANSWER_STOP = re.compile(rf"{BOXED_ANSWER.pattern}|####[ \t]*{NUMBER}[. \t]*\n")


def parse_number(text: str) -> Decimal:
    return Decimal(text.replace(",", "").replace("$", ""))


def clean_completion(text: str) -> str:
    for stop in STOP_STRINGS:
        text = text.split(stop, 1)[0]
    # Grade the first marked or boxed answer before any new attempt.
    endings = [
        m.end()
        for pattern in (MARKED_ANSWER, BOXED_ANSWER)
        if (m := pattern.search(text))
    ]
    return text[: min(endings)].strip() if endings else text.strip()


def parse_answers(text: str) -> tuple[Decimal | None, Decimal | None]:
    """Return the explicit answer and the strict #### answer from the same text."""
    marked = MARKED_ANSWER.search(text)
    if marked:
        answer = parse_number(marked[1])
        return answer, answer
    explicit = BOXED_ANSWER.search(text) or PROSE_ANSWER.search(text)
    return (parse_number(explicit[1]) if explicit else None), None


class FinalAnswerStop(StoppingCriteria):
    """Stop each generated row as soon as it gives a complete marked answer."""

    def __init__(self, tokenizer, prompt_width: int):
        self.tokenizer = tokenizer
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores, **kwargs):
        start = max(self.prompt_width, input_ids.shape[1] - 48)
        tails = self.tokenizer.batch_decode(
            input_ids[:, start:], skip_special_tokens=True
        )
        return torch.tensor(
            [bool(FINAL_ANSWER_STOP.search(text)) for text in tails],
            device=input_ids.device,
            dtype=torch.bool,
        )


def load_small_post_trained_model(config: Config):
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name, revision=config.model_revision
    )
    tokenizer.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            config.model_name,
            revision=config.model_revision,
            dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        )
        .to(device)
        .eval()
    )
    print(f"Frozen model: {config.model_name} on {device}")
    return model, tokenizer


def synchronize(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def generate_gsm8k(
    model,
    tokenizer,
    questions,
    demonstrations,
    config: Config,
    *,
    num_samples: int,
    temperature: float | None = None,
    top_p: float | None = None,
) -> dict[int, list[Completion]]:
    torch.manual_seed(config.seed)
    eos_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    stop_ids = set(eos_ids) | {tokenizer.pad_token_id}
    generation = GenerationConfig(
        num_beams=1,
        do_sample=temperature is not None,
        temperature=temperature,
        top_p=top_p,
        top_k=0 if temperature is not None else None,
        max_new_tokens=config.max_new_tokens,
        num_return_sequences=num_samples,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_ids,
        stop_strings=STOP_STRINGS,
    )

    device = model.device
    ids = list(questions)
    samples = {idx: [] for idx in ids}
    seconds = 0.0
    for start in range(0, len(ids), config.batch_size):
        batch_ids = ids[start : start + config.batch_size]
        prompts = [gsm8k_prompt(demonstrations, questions[idx][0]) for idx in batch_ids]
        inputs = tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(device)
        width = inputs.input_ids.shape[1]
        synchronize(device)
        begin = time.perf_counter()
        output = model.generate(
            **inputs,
            generation_config=generation,
            tokenizer=tokenizer,
            stopping_criteria=StoppingCriteriaList([FinalAnswerStop(tokenizer, width)]),
        )
        synchronize(device)
        seconds += time.perf_counter() - begin

        # generate() groups samples for a prompt together. Strip the padded
        # input and the first EOS/pad plus any following batch padding.
        for row, tokens in enumerate(output[:, width:].tolist()):
            idx = batch_ids[row // num_samples]
            end = next(
                (i for i, token in enumerate(tokens) if token in stop_ids), len(tokens)
            )
            raw = tokenizer.decode(tokens[:end], skip_special_tokens=True)
            hit_cap = (
                end == config.max_new_tokens
                and not FINAL_ANSWER_STOP.search(raw)
                and not any(stop in raw for stop in STOP_STRINGS)
            )
            text = clean_completion(raw)
            answer, strict = parse_answers(text)
            samples[idx].append(Completion(text, answer, strict, end, hit_cap))

    label = "greedy" if temperature is None else f"T={temperature:g}, top-p={top_p:g}"
    print(
        f"  {label}: {len(ids)} questions × {num_samples} sample(s), {seconds:.1f}s generation",
        flush=True,
    )
    return samples


# Voting and evaluation

def vote(completions: list[Completion]) -> Decimal | None:
    """Pick the majority answer of the sampled completions to one question.

    Args:
        completions: the sampled completions to one question. A completion
            whose `answer` is None has no parsed answer and does not vote.

    Returns:
        The most frequent parsed answer. A tie goes to the answer that appears
        first in `completions`. None if no completion has a parsed answer.

    Example:
        completions with answers [3, 5, 5] -> Decimal('5')
        completions with answers [7, 3, 3, 7] -> Decimal('7')
        completions with answers [None, None, 4] -> Decimal('4')
    """
    answers = [c.answer for c in completions if c.answer is not None]
    if not answers:
        return None
    counter = Counter(answers)

    return max(counter, key=lambda ans: (counter[ans], -answers.index(ans)))


def evaluate_sample_budget(questions, samples, sampling_budget: int) -> dict:
    """Score the first `sampling_budget` samples of every question.

    Args:
        questions: maps a question id to (question text, ground truth answer).
        samples: maps a question id to its list of sampled completions, as
            generate_gsm8k returns.
        sampling_budget: K, the number of samples to use per question. Use the
            first K samples of each question.

    Returns:
        A dict with the keys:
            k: the sampling budget K.
            maj_at_k: the fraction of questions whose vote over the K samples
                equals the ground truth.
            pass_at_k: the fraction of questions where at least one of the K
                samples has the ground truth answer.
            parsed: the fraction of the K samples of all questions that have a
                parsed answer.
            tokens: the mean number of generated tokens per question, summed
                over the K samples.

    Example:
        Two questions with ground truths 5 and 2, K=2, sampled answers
        [5, 1] (10 and 20 tokens) and [3, 2] (10 and 10 tokens) ->
        {'k': 2, 'maj_at_k': 0.5, 'pass_at_k': 1.0, 'parsed': 1.0, 'tokens': 25.0}
    """
    maj_correct = 0
    pass_correct = 0
    parsed_count = 0
    total_tokens = 0
    for idx, (question, gold) in questions.items():
        completions = samples[idx][:sampling_budget]
        vote_answer = vote(completions)
        if vote_answer == gold:
            maj_correct += 1
        if any(c.answer == gold for c in completions):
            pass_correct += 1
        parsed_count += sum(1 for c in completions if c.answer is not None)
        total_tokens += sum(c.tokens for c in completions)

    num_questions = len(questions)
    return {
        "k": sampling_budget,
        "maj_at_k": maj_correct / num_questions,
        "pass_at_k": pass_correct / num_questions,
        "parsed": parsed_count / (num_questions * sampling_budget),
        "tokens": total_tokens / num_questions,
    }
    

def report_sample_budgets(results) -> None:
    print(
        f"\n{'Decoding':<24} {'K':>2} {'maj@K':>8} {'pass@K':>8} "
        f"{'Parsed samples':>14} {'Tokens/question':>16}"
    )
    for label, row in results:
        print(
            f"{label:<24} {row['k']:2d} {row['maj_at_k']:8.1%} {row['pass_at_k']:8.1%} "
            f"{row['parsed']:14.1%} {row['tokens']:16.1f}"
        )
    print("maj@K and pass@K count questions. 'Parsed samples' counts completions.")


def try_sampling_settings(
    model, tokenizer, questions, demonstrations, config, baseline
) -> None:
    """Compare sampling settings at a fixed budget of four samples per question.

    Args:
        model, tokenizer: the post-trained model and its tokenizer.
        questions, demonstrations: the GSM8K slice and few-shot demonstrations.
        config: the lab configuration.
        baseline: (label, result) of the T=0.6, top-p=0.95 run at K=4, where
            result is the dict that evaluate_sample_budget returns.

    Returns nothing. Prints one table row for the baseline and one per new
    sampling setting, in the format of report_sample_budgets.
    """
    print("\nVary temperature and top-p at K=4")
    sweep_results = [baseline]
    TEMP_AND_P_SWEEP = [(0.2, 0.95), (1.0, 0.95), (1.3, 0.95), (1.0, 0.7)]
    for temperature, top_p in TEMP_AND_P_SWEEP:
        samples = generate_gsm8k(
            model,
            tokenizer,
            questions,
            demonstrations,
            config,
            num_samples=4,
            temperature=temperature,
            top_p=top_p,
        )
        label = f"T={temperature:g}, top-p={top_p:g}"
        sweep_results.append((label, evaluate_sample_budget(questions, samples, 4)))
    report_sample_budgets(sweep_results)


# Loaders for supplied Minerva rollouts and scores


def load_minerva_rollouts() -> tuple[list[dict], list[dict]]:
    rollouts = []
    with ZipFile(MINERVA_BUNDLE) as archive:
        for name in MINERVA_FILES:
            with archive.open(f"{MINERVA_DIR}/data/{name}") as member:
                with gzip.GzipFile(fileobj=member) as compressed:
                    rows = [
                        json.loads(line)
                        for line in io.TextIOWrapper(compressed, encoding="utf-8")
                    ]
            rollouts.append(sorted(rows, key=lambda row: row["idx"]))
    base, rl = rollouts
    if [row["idx"] for row in base] != list(range(272)) or len(rl) != len(base):
        raise ValueError("Expected 272 paired Minerva questions.")
    for a, b in zip(base, rl):
        if (a["idx"], a["question"], a["gt"]) != (b["idx"], b["question"], b["gt"]):
            raise ValueError(
                "Minerva question order or ground truth differs between models."
            )
        for row in (a, b):
            if any(
                len(row[key]) != 256
                for key in (
                    "samples",
                    "reference_scores",
                    "token_lens",
                    "finish_reasons",
                )
            ):
                raise ValueError(
                    f"Expected 256 aligned Minerva samples for question {row['idx']}."
                )
    return base, rl


def load_minerva_scores(base, rl) -> tuple[np.ndarray, np.ndarray]:
    """Load one verified Boolean matrix per model, question by completion."""
    return (
        np.array([row["reference_scores"] for row in base], dtype=bool),
        np.array([row["reference_scores"] for row in rl], dtype=bool),
    )


# Minerva pass@K and crossover plot

def estimate_pass_at_k_per_question(scores: np.ndarray, ks) -> np.ndarray:
    """Estimate pass@K for each question from its archived correctness flags.

    Args:
        scores: Boolean array of shape (questions, n). scores[q, i] is True if
            sample i of question q is correct.
        ks: the K values to estimate, each between 1 and n (a list or a range).

    Returns:
        Float array of shape (questions, len(ks)). Entry [q, j] is the unbiased
        estimate of pass@ks[j] for question q: the probability that K samples,
        drawn uniformly without replacement from the n samples of question q,
        include at least one correct sample.

    Example:
        estimate_pass_at_k_per_question(np.array([[1, 1, 0, 0]], dtype=bool), [1, 2, 4])
        -> array([[0.5       , 0.83333333, 1.        ]])
    """
    c, n = scores.sum(axis=1), scores.shape[1]
    pass_at_k = []
    for k in ks:

        idx = np.arange(n-k+1, n + 1, dtype=float)
        factors = 1.0 - c[:, None] / idx
        vals = 1.0 - np.prod(factors, axis=1)
        pass_at_k.append(np.where(n - c < k, 1.0, vals))
        
    return np.stack(pass_at_k, axis=1)


def plot_minerva_curves(ks, base, rl, crossover_k, figure_path: Path) -> None:
    """Plot the pass@K curves of the base and the RL model, and save the figure.

    Args:
        ks: the K values, in increasing order.
        base: the base model's pass@K for each K, averaged over questions.
        rl: the RL model's pass@K for each K, averaged over questions.
        crossover_k: the first K where the base model's pass@K is higher than
            the RL model's, or None if it never is.
        figure_path: where to save the figure.

    Returns nothing.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, base, label="Qwen2.5-7B (base)", color="C0")
    ax.plot(ks, rl, label="SimpleRL-Zoo (RL)", color="C1")
    if crossover_k is not None:
        ax.axvline(crossover_k, color="C2", linestyle="--", label=f"crossover at K={crossover_k}")
    ax.set(
        xlabel="K (number of samples)",
        ylabel="pass@K (fraction of questions with ≥1 correct sample)",
        title="Minerva Math · pass@K of base and RL models",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)


def compare_base_to_rl_model(base_correct, rl_correct, figure_path: Path):
    """Compare the pass@K curves of the base and the RL model on Minerva Math.

    Args:
        base_correct: Boolean array of shape (questions, n), the correctness of
            every base-model sample.
        rl_correct: Boolean array of the same shape, for the RL model.
        figure_path: where plot_minerva_curves saves the figure.

    Returns:
        (ks, base_curve, rl_curve, crossover_k):
            ks: the K values you chose, in increasing order, starting at 1 and
                ending at n.
            base_curve, rl_curve: arrays with one value per K, the pass@K of
                each model averaged over all questions.
            crossover_k: the first K in ks where base_curve is higher than
                rl_curve, or None if there is no such K.
        Calls plot_minerva_curves once, and prints the path of the figure.
    """
    ks = np.arange(1, base_correct.shape[1] + 1)
    base_curve = estimate_pass_at_k_per_question(base_correct, ks).mean(axis=0)
    rl_curve = estimate_pass_at_k_per_question(rl_correct, ks).mean(axis=0)
    crossover_k = None
    for i, (base_val, rl_val) in enumerate(zip(base_curve, rl_curve)):
        if base_val > rl_val:
            crossover_k = ks[i]
            break

    plot_minerva_curves(ks, base_curve, rl_curve, crossover_k, figure_path)
    print(f"Plot: {figure_path.resolve()}")
    return ks, base_curve, rl_curve, crossover_k


def plot_success_count_histogram(base_correct, rl_correct, figure_path: Path) -> None:
    """Plot how many questions fall in each range of correct rollouts, per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = base_correct.shape[1]
    edges = [0, 1, 9, 65, 193, n + 1]
    labels = ["0", "1-8", "9-64", "65-192", f"193-{n}"]
    base_counts, _ = np.histogram(base_correct.sum(axis=1), bins=edges)
    rl_counts, _ = np.histogram(rl_correct.sum(axis=1), bins=edges)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, base_counts, width=0.4, label="Qwen2.5-7B (base)")
    ax.bar(x + 0.2, rl_counts, width=0.4, label="SimpleRL-Zoo (RL)")
    ax.set_xticks(x, labels=labels)
    ax.set(
        xlabel=f"Correct rollouts per question (c, out of {n})",
        ylabel="Number of questions",
        title="Minerva Math · questions by number of correct rollouts",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)


def run_stage1(config: Config) -> None:
    model, tokenizer = load_small_post_trained_model(config)
    questions, demonstrations = load_gsm8k_slice(config)

    print("\n1a. Greedy decoding")
    greedy = generate_gsm8k(
        model, tokenizer, questions, demonstrations, config, num_samples=1
    )
    example_idx = next(iter(questions))
    question, gold = questions[example_idx]
    completion = greedy[example_idx][0]

    # Print the first question and its greedy solution
    print(f"\nAn example question, GT answer, and greedy solution:")
    print(f"Question: {question}\nGround Truth Answer: {gold}.")
    print(f"Greedy solution (parsed answer: {completion.answer}):\n{completion.text}")

    print("\n1b. Sampling and voting")
    temperature, top_p = 0.6, 0.95
    label = f"T={temperature:g}, top-p={top_p:g}"
    samples = generate_gsm8k(
        model,
        tokenizer,
        questions,
        demonstrations,
        config,
        num_samples=4,
        temperature=temperature,
        top_p=top_p,
    )
    print("\nTwo sampled solutions to the same question")
    for i, completion in enumerate(samples[example_idx][:2], start=1):
        print(f"\nSample {i} (parsed answer: {completion.answer})\n{completion.text}")

    # Reuse prefixes of the same four samples to compare sampling budgets.
    greedy_result = evaluate_sample_budget(questions, greedy, 1)
    budgets = [
        (label, evaluate_sample_budget(questions, samples, k)) for k in (1, 2, 4)
    ]
    report_sample_budgets([("Greedy", greedy_result), *budgets])
    gain = budgets[-1][1]["maj_at_k"] - greedy_result["maj_at_k"]
    print(f"maj@4 vs. greedy: {gain * 100:+.1f} percentage points.")

    print("\n1c. Sampling settings")
    try_sampling_settings(
        model, tokenizer, questions, demonstrations, config, budgets[-1]
    )


def run_stage2(config: Config) -> None:
    print("\n2. Which model benefits more from repeated sampling?")
    base, rl = load_minerva_rollouts()
    base_correct, rl_correct = load_minerva_scores(base, rl)
    # Stage 1 measured whether a particular prefix contained a correct answer.
    # Here, estimate that probability for a uniform K-subset of the archive.
    compare_base_to_rl_model(base_correct, rl_correct, config.figure_path)
    plot_success_count_histogram(base_correct, rl_correct, config.histogram_path)
    print(f"Histogram: {config.histogram_path.resolve()}")


def parse_args() -> argparse.Namespace:
    """Each flag runs one stage of the lab; with no flags, every stage runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage1",
        action="store_true",
        help="GSM8K: greedy decoding, sampling, and majority voting",
    )
    parser.add_argument(
        "--stage2",
        action="store_true",
        help="Minerva Math: pass@K of the base and the RL model",
    )
    args = parser.parse_args()
    if not any(vars(args).values()):
        for name in vars(args):
            setattr(args, name, True)
    return args


def main() -> None:
    args = parse_args()
    config = Config()
    if args.stage1:
        run_stage1(config)
    if args.stage2:
        run_stage2(config)


if __name__ == "__main__":
    main()
