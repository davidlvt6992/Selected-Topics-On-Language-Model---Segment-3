#!/usr/bin/env python3
"""Tests for lab 3-2. Usage: python test_3_2.py [todo_number ...]"""

import copy
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

LAB_PATH = Path(__file__).resolve().parent / "lab-3-2-dpo.py"
I = -100
MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"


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


_TOKENIZER = None


def tokenizer():
    """The SmolLM2 tokenizer, loaded once and shared by the checks."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _TOKENIZER


class FixedLogits(nn.Module):
    """Returns the same logits whatever the input, like a causal LM would."""

    def __init__(self, logits):
        super().__init__()
        self.logits = nn.Parameter(logits)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.logits)


class TinyLM(nn.Module):
    """A deterministic toy causal LM: model(input_ids=...).logits."""

    def __init__(self, vocab_size, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, 8)
        self.head = nn.Linear(8, vocab_size)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.head(torch.tanh(self.embed(input_ids))))


PAIR = {"prompt": "The film", "chosen": " was wonderful", "rejected": " was dull"}


def todo_2(lab):
    """TODO 2: dpo_logit"""
    return [
        check("Test that dpo_logit returns beta times the reference-relative margin of one pair",
              lambda: lab.dpo_logit(torch.tensor(-3.0), torch.tensor(-5.5), torch.tensor(-4.0), torch.tensor(-5.0), 0.1).item(),
              0.15, close),
        check("Test that dpo_logit returns one DPO logit per pair of a batch",
              lambda: lab.dpo_logit(
                  torch.tensor([-1.0, -2.0, -7.5]),
                  torch.tensor([-2.0, -1.0, -3.0]),
                  torch.tensor([-1.5, -2.0, -6.0]),
                  torch.tensor([-1.5, -1.5, -4.0]),
                  0.5,
              ).tolist(),
              [0.5, -0.25, -1.25], all_close),
        check("Test that dpo_logit returns zeros when the model and the reference give the same log-probabilities",
              lambda: lab.dpo_logit(
                  torch.tensor([-4.0, -9.0]),
                  torch.tensor([-2.0, -1.0]),
                  torch.tensor([-4.0, -9.0]),
                  torch.tensor([-2.0, -1.0]),
                  0.1,
              ).tolist(),
              [0.0, 0.0], all_close),
    ]


def todo_3(lab):
    """TODO 3: dpo_loss"""
    return [
        check("Test that dpo_loss returns the correct loss for a zero DPO logit",
              lambda: lab.dpo_loss(torch.tensor([0.0])).item(),
              0.6931471824645996, close),
        check("Test that dpo_loss returns the mean loss over the pairs of a batch",
              lambda: lab.dpo_loss(torch.tensor([1.0, -2.0, 3.0])).item(),
              0.8295924067497253, close),
        check("Test that dpo_loss stays finite and correct for a very negative DPO logit",
              lambda: lab.dpo_loss(torch.tensor([-200.0])).item(),
              200.0, close),
        check("Test that dpo_loss returns a scalar tensor",
              lambda: lab.dpo_loss(torch.tensor([1.0, -2.0, 3.0])).dim(),
              0),
    ]


def logprob_case():
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 4, 5, generator=generator)
    labels = torch.tensor([[I, I, 3, 1], [I, 2, 0, 4]])
    return FixedLogits(logits), torch.zeros(2, 4, dtype=torch.long), labels


def todo_1(lab):
    """TODO 1: completion_logprob"""
    def batch_values():
        model, input_ids, labels = logprob_case()
        return lab.completion_logprob(model, input_ids, labels).tolist()

    def all_prompt():
        model, input_ids, _ = logprob_case()
        labels = torch.full((2, 4), I)
        return lab.completion_logprob(model, input_ids, labels).tolist()

    def keeps_graph():
        model, input_ids, labels = logprob_case()
        return lab.completion_logprob(model, input_ids, labels).requires_grad

    return [
        check("Test that completion_logprob returns, for each sequence, the sum of the log-probabilities of its completion tokens",
              batch_values, [-3.2187116146087646, -8.350229263305664], all_close),
        check("Test that completion_logprob returns zero for sequences with no completion tokens",
              all_prompt, [0.0, 0.0], all_close),
        check("Test that completion_logprob returns a tensor that gradients can flow through",
              keeps_graph, True),
    ]


def todo_4(lab):
    """TODO 4: load_sft_models"""
    config = lab.Config(device="cpu")
    loaded = {}

    def load():
        if not loaded:
            model, reference, loaded_tokenizer = lab.load_sft_models(config)
            loaded.update(model=model, reference=reference, tokenizer=loaded_tokenizer)
        return loaded

    def last_logits(model):
        input_ids = torch.tensor([[1348, 7704, 436]])
        with torch.no_grad():
            return model(input_ids=input_ids).logits[0, -1, :3].float().tolist()

    def adapter_close(got, expected):
        # Loose enough for float32 or bfloat16 weights; the base model without
        # the adapter gives [10.81, -4.12, -4.00].
        return len(got) == len(expected) and all(abs(g - e) < 0.05 for g, e in zip(got, expected))

    def count_trainable(model):
        return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    def reference_after_model_change():
        models = load()
        with torch.no_grad():
            for parameter in models["model"].parameters():
                if parameter.requires_grad:
                    parameter.add_(0.1)
        return last_logits(models["reference"])

    return [
        check("Test that load_sft_models returns the tokenizer of config.model_name",
              lambda: load()["tokenizer"]("This movie was")["input_ids"],
              [1348, 7704, 436]),
        check("Test that load_sft_models returns a model with the SFT adapter loaded on top of the base model",
              lambda: last_logits(load()["model"]), [8.625, -4.46875, -4.3125], adapter_close),
        check("Test that load_sft_models returns a reference with the SFT adapter loaded on top of the base model",
              lambda: last_logits(load()["reference"]), [8.625, -4.46875, -4.3125], adapter_close),
        check("Test that load_sft_models makes only the adapter weights of the model trainable",
              lambda: count_trainable(load()["model"]), 2442240),
        check("Test that load_sft_models returns a reference with no trainable parameters",
              lambda: count_trainable(load()["reference"]), 0),
        check("Test that a change to the model's weights leaves the reference unchanged",
              reference_after_model_change, [8.625, -4.46875, -4.3125], adapter_close),
    ]


def todo_5(lab):
    """TODO 5: tokenize_completion and tokenize_dpo_example"""
    def as_lists(tokenized):
        return {key: value.tolist() for key, value in tokenized.items()}

    def dtypes():
        tokenized = lab.tokenize_completion(tokenizer(), "The film", " was fine")
        return {key: value.dtype for key, value in tokenized.items()}

    def too_long():
        config = lab.Config(device="cpu", max_length=3)
        lab.tokenize_dpo_example(tokenizer(), PAIR, config)

    return [
        check("Test that tokenize_completion puts IGNORE_INDEX in the labels at every prompt position",
              lambda: as_lists(lab.tokenize_completion(tokenizer(), "The film", " was fine")),
              {"input_ids": [504, 4771, 436, 4979], "labels": [I, I, 436, 4979]}),
        check("Test that tokenize_completion tokenizes the prompt and the completion separately when joining them would merge tokens",
              lambda: as_lists(lab.tokenize_completion(tokenizer(), "I love", "d it")),
              {"input_ids": [57, 2606, 84, 357], "labels": [I, I, 84, 357]}),
        check("Test that tokenize_completion returns long tensors",
              dtypes, {"input_ids": torch.long, "labels": torch.long}),
        check("Test that tokenize_dpo_example tokenizes the chosen and the rejected completion of a pair",
              lambda: as_lists(lab.tokenize_dpo_example(tokenizer(), PAIR, lab.Config(device="cpu"))),
              {
                  "chosen_input_ids": [504, 4771, 436, 8264],
                  "chosen_labels": [I, I, 436, 8264],
                  "rejected_input_ids": [504, 4771, 436, 19724],
                  "rejected_labels": [I, I, 436, 19724],
              }),
        check_raises("Test that tokenize_dpo_example raises ValueError('... max_length') for a pair longer than config.max_length",
                     too_long, ValueError, "max_length"),
    ]


def tiny_batch():
    return {
        "chosen_input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
        "chosen_labels": torch.tensor([[I, I, 3, 4, 5]]),
        "rejected_input_ids": torch.tensor([[1, 2, 6, 7]]),
        "rejected_labels": torch.tensor([[I, I, 6, 7]]),
    }


def todo_7(lab):
    """TODO 7: dpo_train_step"""
    config = lab.Config(device="cpu")

    def run_steps(count):
        model = TinyLM(11, 0)
        reference = copy.deepcopy(model)
        reference.requires_grad_(False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        outputs = [lab.dpo_train_step(model, reference, tiny_batch(), optimizer, config) for _ in range(count)]
        return model, reference, outputs

    def first_step():
        _, _, outputs = run_steps(1)
        return [outputs[0]["loss"].item(), outputs[0]["dpo_logits"].tolist()]

    def later_steps():
        _, _, outputs = run_steps(3)
        return [[output["loss"].item(), output["dpo_logits"].item()] for output in outputs[1:]]

    def reference_unchanged():
        _, reference, _ = run_steps(2)
        return reference.head.bias[:3].tolist()

    def outputs_detached():
        _, _, outputs = run_steps(1)
        return [outputs[0]["loss"].requires_grad, outputs[0]["dpo_logits"].requires_grad]

    def model_in_train_mode():
        model = TinyLM(11, 0).eval()
        reference = copy.deepcopy(model)
        reference.requires_grad_(False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        lab.dpo_train_step(model, reference, tiny_batch(), optimizer, config)
        return model.training

    return [
        check("Test that the first dpo_train_step, with a model equal to the reference, returns the loss and DPO logits of zero margin",
              first_step, [0.6931471824645996, [0.0]],
              lambda got, expected: close(got[0], expected[0]) and all_close(got[1], expected[1])),
        check("Test that later dpo_train_step calls return the loss and DPO logits of the updated model",
              later_steps, [[0.6685053110122681, 0.049906350672245026], [0.6452676653862, 0.09816727787256241]],
              lambda got, expected: all(all_close(g, e) for g, e in zip(got, expected))),
        check("Test that dpo_train_step leaves the reference unchanged",
              reference_unchanged, TinyLM(11, 0).head.bias[:3].tolist(), all_close),
        check("Test that dpo_train_step returns a detached loss and detached DPO logits",
              outputs_detached, [False, False]),
        check("Test that dpo_train_step leaves the model in training mode",
              model_in_train_mode, True),
    ]


def todo_8(lab):
    """TODO 8: score_pair"""
    config = lab.Config(device="cpu")

    def different_models():
        model = TinyLM(len(tokenizer()), 1)
        reference = TinyLM(len(tokenizer()), 2)
        return list(lab.score_pair(model, reference, PAIR, tokenizer(), config))

    def same_model():
        model = TinyLM(len(tokenizer()), 1)
        return list(lab.score_pair(model, model, PAIR, tokenizer(), config))

    def returns_floats():
        model = TinyLM(len(tokenizer()), 1)
        return [type(value) for value in lab.score_pair(model, model, PAIR, tokenizer(), config)]

    return [
        check("Test that score_pair returns the DPO logit z and the weight sigma(-z) for a model and a different reference",
              different_models, [0.01544265728443861, 0.49613940715789795], all_close),
        check("Test that score_pair returns a zero DPO logit and an even weight when the model is the reference",
              same_model, [0.0, 0.5], all_close),
        check("Test that score_pair returns Python floats",
              returns_floats, [float, float]),
    ]


TODOS = {
    1: ("completion_logprob", todo_1),
    2: ("dpo_logit", todo_2),
    3: ("dpo_loss", todo_3),
    4: ("load_sft_models", todo_4),
    5: ("tokenize_completion and tokenize_dpo_example", todo_5),
    7: ("dpo_train_step", todo_7),
    8: ("score_pair", todo_8),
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
