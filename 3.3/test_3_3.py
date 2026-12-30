#!/usr/bin/env python3
"""Tests for lab 3-3. Usage: python test_3_3.py [todo_number ...]"""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

LAB_PATH = Path(__file__).resolve().parent / "lab-3-3-grpo.py"
MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
VOCAB_SIZE = 151936


def load_lab():
    spec = importlib.util.spec_from_file_location("lab", LAB_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lab"] = module
    spec.loader.exec_module(module)
    return module


def check(name, got_fn, expected, compare=None):
    """Run got_fn(), compare against expected, print a PASS/FAIL line."""
    try:
        got = got_fn()
    except NotImplementedError:
        print(f"  [FAIL] {name}\n         not implemented yet")
        return False
    except Exception as error:
        print(f"  [FAIL] {name}\n         raised {type(error).__name__}: {error}")
        return False
    ok = compare(got, expected) if compare else got == expected
    if ok:
        print(f"  [PASS] {name}")
    else:
        print(f"  [FAIL] {name}\n         expected {expected!r}\n         got      {got!r}")
    return ok


def check_raises(name, fn, exc_type, message_substring):
    try:
        fn()
    except exc_type as error:
        if message_substring in str(error):
            print(f"  [PASS] {name}")
            return True
        print(f"  [FAIL] {name}\n         expected message containing {message_substring!r}\n         got      {str(error)!r}")
        return False
    except Exception as error:
        print(f"  [FAIL] {name}\n         expected {exc_type.__name__}, got {type(error).__name__}: {error}")
        return False
    print(f"  [FAIL] {name}\n         expected {exc_type.__name__}, nothing raised")
    return False


def close(got, expected):
    return math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-6)


def all_close(got, expected):
    return len(got) == len(expected) and all(close(g, e) for g, e in zip(got, expected))


def within(tolerance):
    def compare(got, expected):
        return abs(got - expected) <= tolerance
    return compare


_TOKENIZER = None


def tokenizer():
    """The Qwen3 tokenizer, loaded once and shared by the checks."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _TOKENIZER


class TinyLM(nn.Module):
    """A deterministic toy causal LM: model(input_ids=...).logits."""

    def __init__(self, vocab_size, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, 8)
        self.head = nn.Linear(8, vocab_size)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.head(torch.tanh(self.embed(input_ids))))


def tiny_qwen():
    """A one-layer, randomly initialized Qwen3 model that supports generate()."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        initializer_range=1.0,
        tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(config)


def todo_1(lab):
    """TODO 1: manual_calculate_grpo_advantage"""
    def advantages():
        values = list(lab.manual_calculate_grpo_advantage())
        if any(value is Ellipsis for value in values):
            raise NotImplementedError
        return values

    def group(index):
        return advantages()[3 * index : 3 * index + 3]

    def group_mean(index):
        return sum(group(index)) / 3

    def group_std(index):
        values = group(index)
        mean = sum(values) / 3
        return math.sqrt(sum((value - mean) ** 2 for value in values) / 3)

    def first_group_order():
        a, b, c = group(0)
        return a == c and b > a

    def second_group_order():
        a, b, c = group(1)
        return b == c and b > a

    return [
        check("Test that manual_advantages holds one advantage per rollout",
              lambda: len(advantages()), 6),
        check("Test that the first advantage in manual_advantages is correct to two decimals",
              lambda: round(advantages()[0], 2), -0.71),
        check("Test that the advantages of the first group average to zero",
              lambda: group_mean(0), 0.0, within(0.01)),
        check("Test that the advantages of the second group average to zero",
              lambda: group_mean(1), 0.0, within(0.01)),
        check("Test that the advantages of the first group have a standard deviation close to 1",
              lambda: group_std(0), 1.0, within(0.01)),
        check("Test that the advantages of the second group have a standard deviation close to 1",
              lambda: group_std(1), 1.0, within(0.01)),
        check("Test that in the first group, equal rewards get equal advantages and the higher reward gets the larger advantage",
              first_group_order, True),
        check("Test that in the second group, equal rewards get equal advantages and the higher reward gets the larger advantage",
              second_group_order, True),
    ]


def todo_2(lab):
    """TODO 2: sample_rollouts"""
    prompts = ["Question: 2+2?\nAnswer:", "Hi"]
    near_greedy = lab.Config(device="cpu", group_size=2, max_new_tokens=4, temperature=1e-5)
    sampled = lab.Config(device="cpu", group_size=3, max_new_tokens=6)
    model = tiny_qwen()

    def near_greedy_batch():
        return lab.sample_rollouts(model, tokenizer(), prompts, near_greedy)

    def near_greedy_single():
        return lab.sample_rollouts(model, tokenizer(), ["Hi"], near_greedy)

    def sampled_batch():
        torch.manual_seed(1)
        return lab.sample_rollouts(model, tokenizer(), prompts, sampled)

    return [
        check("Test that sample_rollouts returns config.group_size completions per prompt",
              lambda: len(sampled_batch()), 6),
        check("Test that sample_rollouts returns completions that do not contain their prompts",
              lambda: [any(prompt in completion for prompt in prompts) for completion in sampled_batch()],
              [False] * 6),
        check("Test that sample_rollouts samples different completions within a group",
              lambda: [len(set(sampled_batch()[i : i + 3])) for i in (0, 3)], [3, 3]),
        check("Test that sample_rollouts at a near-zero temperature returns the correct completions, grouped by prompt in prompt order",
              near_greedy_batch,
              [" rejected muteutra mute", " rejected muteutra mute",
               "_signed-json pooling燃烧", "_signed-json pooling燃烧"]),
        check("Test that sample_rollouts at a near-zero temperature gives a short prompt the same completion alone as in a padded batch",
              near_greedy_single,
              ["_signed-json pooling燃烧", "_signed-json pooling燃烧"]),
    ]


def todo_3(lab):
    """TODO 3: compute_rewards"""
    completions = ["so #### 1,234.", "The answer is 7.", "#### 5 then #### 6", "#### $12", "#### 7"]
    answers = ["1234", "7", "6", "12", "8"]

    def rewards():
        return lab.compute_rewards(completions, answers)[0]

    return [
        check("Test that compute_rewards gives reward 1 exactly to completions whose final answer matches the reference",
              lambda: rewards().tolist(), [1.0, 0.0, 1.0, 1.0, 0.0]),
        check("Test that compute_rewards returns the parsed final answer of each completion, or None when there is none",
              lambda: lab.compute_rewards(completions, answers)[1],
              ["1234", None, "6", "12", "7"]),
        check("Test that compute_rewards returns the rewards as a float32 tensor",
              lambda: rewards().dtype, torch.float32),
        check("Test that compute_rewards returns empty rewards and parsed answers for an empty batch", lambda: (lab.compute_rewards([], [])[0].tolist(), lab.compute_rewards([], [])[1]),
              ([], [])),
    ]


def todo_4(lab):
    """TODO 4: group_normalized_advantages"""
    return [
        check("Test that group_normalized_advantages normalizes the rewards within each group of a batch",
              lambda: lab.group_normalized_advantages(torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 1.0]), 3).tolist(),
              [-0.7069568634033203, 1.413913607597351, -0.7069568634033203,
               -1.4139137268066406, 0.7069568037986755, 0.7069568037986755], all_close),
        check("Test that group_normalized_advantages returns zeros for groups whose rewards are all equal",
              lambda: lab.group_normalized_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]), 2).tolist(),
              [0.0, 0.0, 0.0, 0.0], all_close),
        check("Test that group_normalized_advantages uses the group size it receives",
              lambda: lab.group_normalized_advantages(torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]), 4).tolist(),
              [-0.5772169828414917, 1.731650948524475, -0.5772169828414917, -0.5772169828414917,
               0.9998000264167786, 0.9998000264167786, -0.9998000264167786, -0.9998000264167786], all_close),
        check("Test that group_normalized_advantages normalizes rewards that are not 0 or 1",
              lambda: lab.group_normalized_advantages(torch.tensor([0.5, 2.0, -1.0]), 3).tolist(),
              [0.0, 1.2246447801589966, -1.2246447801589966], all_close),
        check("Test that group_normalized_advantages returns a flat tensor with one advantage per rollout",
              lambda: tuple(lab.group_normalized_advantages(torch.tensor([0.0, 1.0, 0.0, 1.0]), 2).shape),
              (4,)),
    ]


def todo_5(lab):
    """TODO 5: completion_mean_logprob"""
    config = lab.Config(device="cpu")
    model = TinyLM(VOCAB_SIZE, 0)

    def value(prompt, completion):
        return lab.completion_mean_logprob(model, tokenizer(), prompt, completion, config)

    return [
        check("Test that completion_mean_logprob returns the mean log-probability of the completion tokens",
              lambda: value("The answer is", " 42").item(), -12.294306755065918, close),
        check("Test that completion_mean_logprob tokenizes the prompt and the completion separately when joining them would merge tokens",
              lambda: value("I love", "d it").item(), -11.49467658996582, close),
        check("Test that completion_mean_logprob returns the correct value for an empty completion",
              lambda: value("Hi", "").item(), -12.090636253356934, close),
        check("Test that completion_mean_logprob returns a scalar tensor",
              lambda: value("The answer is", " 42").dim(), 0),
        check("Test that completion_mean_logprob returns a tensor that gradients can flow through", lambda: value("The answer is", " 42").requires_grad, True),
    ]


def todo_6(lab):
    """TODO 6: grpo_train_step"""
    prompts = ["Q: 2+3?\nA:", "Q: 1+1?\nA:"]
    answers = ["5", "2"]
    runs = {}

    def run(name, completions):
        if name not in runs:
            model = TinyLM(VOCAB_SIZE, 3)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            before = [parameter.detach().clone() for parameter in model.parameters()]
            original = lab.sample_rollouts
            lab.sample_rollouts = lambda *args, **kwargs: list(completions)
            try:
                diagnostics = lab.grpo_train_step(
                    model, tokenizer(), prompts, answers, optimizer,
                    lab.Config(device="cpu", group_size=3),
                )
            finally:
                lab.sample_rollouts = original
            change = sum(
                (parameter.detach() - old).abs().sum().item()
                for parameter, old in zip(model.parameters(), before)
            )
            runs[name] = (diagnostics, change)
        return runs[name]

    mixed = [" #### 5", " #### 4", " no idea", " #### 2", " #### 2", " #### 3"]
    all_wrong = [" #### 4", " #### 4", " no", " #### 3", " #### 3", " x"]

    return [
        check("Test that grpo_train_step returns the correct loss for a batch of mixed rewards",
              lambda: run("mixed", mixed)[0]["loss"], -0.051217079162597656, close),
        check("Test that grpo_train_step returns the mean reward of the batch",
              lambda: run("mixed", mixed)[0]["reward"], 0.5, close),
        check("Test that grpo_train_step returns the fraction of rollouts with a parsed final answer",
              lambda: run("mixed", mixed)[0]["format_rate"], 0.8333333333333334, close),
        check("Test that grpo_train_step returns the reward of every rollout",
              lambda: run("mixed", mixed)[0]["rewards"], [1.0, 0.0, 0.0, 1.0, 1.0, 0.0]),
        check("Test that grpo_train_step returns the group-normalized advantage of every rollout",
              lambda: run("mixed", mixed)[0]["advantages"],
              [1.413913607597351, -0.7069568634033203, -0.7069568634033203,
               0.7069568037986755, 0.7069568037986755, -1.4139137268066406], all_close),
        check("Test that grpo_train_step returns the parsed final answer of every rollout",
              lambda: run("mixed", mixed)[0]["parsed"], ["5", "4", None, "2", "2", "3"]),
        check("Test that grpo_train_step returns the sampled completions in order",
              lambda: run("mixed", mixed)[0]["completions"], mixed),
        check("Test that grpo_train_step changes the parameters by one optimizer step of the correct size",
              lambda: run("mixed", mixed)[1], 0.3309507295489311,
              lambda got, expected: math.isclose(got, expected, rel_tol=1e-4)),
        check("Test that grpo_train_step returns a zero loss when every rollout is wrong",
              lambda: run("all_wrong", all_wrong)[0]["loss"], 0.0, close),
        check("Test that grpo_train_step leaves the parameters unchanged when every rollout is wrong",
              lambda: run("all_wrong", all_wrong)[1], 0.0),
    ]


TODOS = {
    1: ("manual_calculate_grpo_advantage", todo_1),
    2: ("sample_rollouts", todo_2),
    3: ("compute_rewards", todo_3),
    4: ("group_normalized_advantages", todo_4),
    5: ("completion_mean_logprob", todo_5),
    6: ("grpo_train_step", todo_6),
}


def main():
    requested = sys.argv[1:]
    numbers = [int(n) for n in requested] if requested else sorted(TODOS)
    lab = load_lab()
    passed = total = 0
    for number in numbers:
        title, runner = TODOS[number]
        print(f"TODO {number}: {title}")
        results = runner(lab)
        passed += sum(results)
        total += len(results)
        print()
    print(f"{passed}/{total} checks passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
