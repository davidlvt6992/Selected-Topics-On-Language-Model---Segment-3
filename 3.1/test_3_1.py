#!/usr/bin/env python3
"""Tests for lab 3-1. Usage: python test_3_1.py [todo_number ...]"""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

LAB_PATH = Path(__file__).resolve().parent / "lab-3-1-sft.py"
I = -100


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
        print(
            f"  [FAIL] {name}\n         expected {expected!r}\n         got      {got!r}"
        )
    return ok


def check_raises(name, fn, exc_type, message_substring):
    try:
        fn()
    except exc_type as error:
        if message_substring in str(error):
            print(f"  [PASS] {name}")
            return True
        print(
            f"  [FAIL] {name}\n         expected message containing {message_substring!r}\n         got      {str(error)!r}"
        )
        return False
    except Exception as error:
        print(
            f"  [FAIL] {name}\n         expected {exc_type.__name__}, got {type(error).__name__}: {error}"
        )
        return False
    print(f"  [FAIL] {name}\n         expected {exc_type.__name__}, nothing raised")
    return False


def close(got, expected):
    return math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-6)


def all_close(got, expected):
    return len(got) == len(expected) and all(close(g, e) for g, e in zip(got, expected))


def random_logits():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(2, 5, 7, generator=generator)


def shift_case():
    """Logits at position t put almost all mass on the label at t + 1."""
    labels = torch.tensor([[1, 2, 3, 4]])
    logits = torch.full((1, 4, 5), -10.0)
    for position in range(3):
        logits[0, position, labels[0, position + 1]] = 10.0
    return logits, labels


def loss_value(lab, logits, labels):
    return lab.sft_loss(logits, labels).item()


def final_logit_ignored(lab):
    logits, labels = shift_case()
    before = lab.sft_loss(logits, labels).item()
    logits[0, -1] = torch.randn(5) * 50
    after = lab.sft_loss(logits, labels).item()
    return before == after


def ignored_positions_ignored(lab):
    labels = torch.tensor([[I, I, 3, 1, 6], [I, 2, 0, I, I]])
    logits = random_logits()
    before = lab.sft_loss(logits, labels).item()
    # Position 0 of row 0 predicts an ignored label; positions 2-4 of row 1
    # predict ignored labels or nothing at all.
    logits[0, 0] = 100.0
    logits[1, 2:] = -100.0
    after = lab.sft_loss(logits, labels).item()
    return math.isclose(before, after, rel_tol=1e-6)


def loss_is_differentiable_scalar(lab):
    logits = random_logits().requires_grad_()
    labels = torch.tensor([[I, I, 3, 1, 6], [I, 2, 0, I, I]])
    loss = lab.sft_loss(logits, labels)
    loss.backward()
    return loss.dim() == 0 and logits.grad is not None


def todo_1(lab):
    """TODO 1: sft_loss"""
    results = [
        check(
            "Test that sft_loss returns the mean cross-entropy over all answer tokens of a batch",
            lambda: loss_value(
                lab, random_logits(), torch.tensor([[I, I, 3, 1, 6], [I, 2, 0, I, I]])
            ),
            2.3843913078308105,
            close,
        ),
        check(
            "Test that sft_loss returns the correct loss for a batch of one sequence",
            lambda: loss_value(
                lab, random_logits()[:1], torch.tensor([[I, I, 3, 1, 6]])
            ),
            2.240783214569092,
            close,
        ),
        check(
            "Test that sft_loss counts only the answer tokens of a sequence with padding",
            lambda: loss_value(
                lab, random_logits(), torch.tensor([[I, 4, 5, 6, 2], [I, 1, I, I, I]])
            ),
            1.49315345287323,
            close,
        ),
        check(
            "Test that sft_loss compares the logits at each position with the label at the next position",
            lambda: loss_value(lab, *shift_case()),
            0.0,
            close,
        ),
        check(
            "Test that the logits at the final position do not change sft_loss",
            lambda: final_logit_ignored(lab),
            True,
        ),
        check(
            "Test that logits which predict IGNORE_INDEX labels do not change sft_loss",
            lambda: ignored_positions_ignored(lab),
            True,
        ),
        check(
            "Test that sft_loss returns a scalar tensor that gradients can flow through",
            lambda: loss_is_differentiable_scalar(lab),
            True,
        ),
    ]
    return results


class TinyLM(nn.Module):
    """A stand-in for the causal LM: returns an object with a .logits field."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(6, 4)
        self.head = nn.Linear(4, 6)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.head(self.embed(input_ids)))


def make_model_and_optimizer():
    torch.manual_seed(0)
    model = TinyLM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    return model, optimizer


def make_batch():
    return {
        "input_ids": torch.tensor([[0, 1, 2, 3, 4], [5, 4, 3, 2, 1]]),
        "labels": torch.tensor([[I, I, 2, 3, 4], [I, I, I, 2, 1]]),
    }


BIAS_AFTER_ONE_STEP = [
    0.17957943677902222,
    -0.018543798476457596,
    0.15121562778949738,
    0.11324693262577057,
    0.3367200195789337,
    0.37438756227493286,
]


def returns_float(lab):
    model, optimizer = make_model_and_optimizer()
    loss = lab.train_step(model, make_batch(), optimizer, "cpu")
    return type(loss).__name__


def bias_after_step(lab, stale_gradients):
    model, optimizer = make_model_and_optimizer()
    if stale_gradients:
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
    lab.train_step(model, make_batch(), optimizer, "cpu")
    return model.head.bias.tolist()


def sets_train_mode(lab):
    model, optimizer = make_model_and_optimizer()
    model.eval()
    lab.train_step(model, make_batch(), optimizer, "cpu")
    return model.training


def loss_decreases(lab):
    """After 20 steps on one batch, the loss drops below half its first value."""
    model, optimizer = make_model_and_optimizer()
    batch = make_batch()
    losses = [lab.train_step(model, batch, optimizer, "cpu") for _ in range(20)]
    return losses[-1] < 0.5 * losses[0]


def todo_2(lab):
    """TODO 2: train_step"""
    results = [
        check(
            "Test that train_step returns the loss as a Python float",
            lambda: returns_float(lab),
            "float",
        ),
        check(
            "Test that train_step updates the parameters by exactly one optimizer step",
            lambda: bias_after_step(lab, stale_gradients=False),
            BIAS_AFTER_ONE_STEP,
            all_close,
        ),
        check(
            "Test that train_step discards gradients left over from before the step",
            lambda: bias_after_step(lab, stale_gradients=True),
            BIAS_AFTER_ONE_STEP,
            all_close,
        ),
        check(
            "Test that train_step puts the model in training mode",
            lambda: sets_train_mode(lab),
            True,
        ),
        check(
            "Test that repeated train_step calls on one batch at least halve the loss",
            lambda: loss_decreases(lab),
            True,
        ),
    ]
    return results


class CapturedTrainingData(Exception):
    """Raised by the stub train to stop run_stage_2 before any training."""


def stage_2_training_examples(lab):
    """Run run_stage_2 without a model and return the examples passed to train."""
    config = lab.Config()
    splits = {
        name: lab.load_jsonl(config.data_dir / f"{name}.jsonl")
        for name in ("train-actions", "train-refusals", "valid", "test", "ood")
    }
    captured = {}

    def fake_load_model_and_tokenizer(config):
        return None, None

    def fake_make_dataset(examples, tokenizer, config):
        return list(examples)

    def fake_train(model, loader, steps, config):
        captured["examples"] = list(loader.dataset)
        raise CapturedTrainingData()

    originals = (lab.load_model_and_tokenizer, lab.make_dataset, lab.train)
    lab.load_model_and_tokenizer = fake_load_model_and_tokenizer
    lab.make_dataset = fake_make_dataset
    lab.train = fake_train
    try:
        lab.run_stage_2(
            config,
            splits["train-actions"],
            splits["train-refusals"],
            splits["valid"],
            splits["test"],
            splits["ood"],
        )
    except CapturedTrainingData:
        pass
    finally:
        lab.load_model_and_tokenizer, lab.make_dataset, lab.train = originals
    return captured["examples"], splits


def count_leaked_prompts(lab):
    examples, splits = stage_2_training_examples(lab)
    held_out = {
        example["prompt"]
        for name in ("valid", "test", "ood")
        for example in splits[name]
    }
    return len({example["prompt"] for example in examples} & held_out)


def todo_4(lab):
    """TODO 4: mixed_examples and mixed_dataset in run_stage_2"""
    results = [
        check(
            "Test that the stage 2 training data contains no prompt from the validation, test or OOD splits",
            lambda: count_leaked_prompts(lab),
            0,
        ),
    ]
    return results


TODOS = {
    1: ("sft_loss", todo_1),
    2: ("train_step", todo_2),
    4: ("mixed_examples and mixed_dataset", todo_4),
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
