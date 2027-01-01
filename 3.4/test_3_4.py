#!/usr/bin/env python3
"""Tests for lab 3-4. Usage: python test_3_4.py [todo_number ...]"""

import contextlib
import importlib.util
import io
import math
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np

LAB_PATH = Path(__file__).resolve().parent / "lab-3-4-post-training-evaluations.py"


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


def completion(lab, answer, tokens=10):
    """Build a Completion whose parsed answer is `answer` (an int or None)."""
    value = None if answer is None else Decimal(answer)
    return lab.Completion("solution text", value, value, tokens, False)


def answers(lab, values):
    return [completion(lab, value) for value in values]


def close_dict(got, expected):
    if set(got) != set(expected):
        return False
    return all(math.isclose(got[key], expected[key], rel_tol=1e-6) for key in expected)


def close_array(got, expected):
    got = np.asarray(got, dtype=float)
    return got.shape == np.shape(expected) and np.allclose(
        got, expected, rtol=1e-6, atol=1e-12
    )


def todo_1(lab):
    """TODO 1: vote"""
    results = [
        check(
            "Test that vote returns the most frequent parsed answer",
            lambda: lab.vote(answers(lab, [3, 5, 5])),
            Decimal(5),
        ),
        check(
            "Test that vote breaks a tie in favour of the answer that appears first",
            lambda: lab.vote(answers(lab, [7, 3, 3, 7])),
            Decimal(7),
        ),
        check(
            "Test that vote ignores unparsed completions even when they are the majority",
            lambda: lab.vote(answers(lab, [None, None, 4])),
            Decimal(4),
        ),
        check(
            "Test that vote returns None when no completion has a parsed answer",
            lambda: lab.vote(answers(lab, [None, None])),
            None,
        ),
        check(
            "Test that vote returns None for an empty list of completions",
            lambda: lab.vote([]),
            None,
        ),
    ]
    return results


def sample_budget_inputs(lab):
    questions = {
        0: ("question a", Decimal(5)),
        1: ("question b", Decimal(2)),
        2: ("question c", Decimal(9)),
    }
    samples = {
        0: [
            completion(lab, 5, 10),
            completion(lab, 1, 20),
            completion(lab, 1, 30),
            completion(lab, 5, 40),
        ],
        1: [
            completion(lab, 3, 10),
            completion(lab, 2, 10),
            completion(lab, None, 10),
            completion(lab, 3, 10),
        ],
        2: [
            completion(lab, None, 5),
            completion(lab, None, 5),
            completion(lab, 1, 5),
            completion(lab, 1, 5),
        ],
    }
    return questions, samples


def todo_2(lab):
    """TODO 2: evaluate_sample_budget"""
    questions, samples = sample_budget_inputs(lab)
    results = [
        check(
            "Test that evaluate_sample_budget returns exactly the keys k, maj_at_k, pass_at_k, parsed and tokens",
            lambda: sorted(lab.evaluate_sample_budget(questions, samples, 2)),
            ["k", "maj_at_k", "parsed", "pass_at_k", "tokens"],
        ),
        check(
            "Test that evaluate_sample_budget with a budget of one sample gives equal maj@K and pass@K",
            lambda: lab.evaluate_sample_budget(questions, samples, 1),
            {
                "k": 1,
                "maj_at_k": 1 / 3,
                "pass_at_k": 1 / 3,
                "parsed": 2 / 3,
                "tokens": 25 / 3,
            },
            close_dict,
        ),
        check(
            "Test that evaluate_sample_budget counts a question in pass@K when a correct answer loses the vote",
            lambda: lab.evaluate_sample_budget(questions, samples, 2),
            {
                "k": 2,
                "maj_at_k": 1 / 3,
                "pass_at_k": 2 / 3,
                "parsed": 2 / 3,
                "tokens": 20.0,
            },
            close_dict,
        ),
        check(
            "Test that evaluate_sample_budget uses all samples up to the budget, with parsed counted per completion and tokens per question",
            lambda: lab.evaluate_sample_budget(questions, samples, 4),
            {
                "k": 4,
                "maj_at_k": 1 / 3,
                "pass_at_k": 2 / 3,
                "parsed": 0.75,
                "tokens": 160 / 3,
            },
            close_dict,
        ),
    ]
    return results


def todo_5(lab):
    """TODO 5: estimate_pass_at_k_per_question"""
    scores = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [1, 1, 0, 0],
        ],
        dtype=bool,
    )
    results = [
        check(
            "Test that estimate_pass_at_k_per_question returns one row per question and one column per K",
            lambda: np.shape(lab.estimate_pass_at_k_per_question(scores, [1, 2, 4])),
            (4, 3),
        ),
        check(
            "Test that estimate_pass_at_k_per_question gives the unbiased pass@K estimate for every question and K",
            lambda: lab.estimate_pass_at_k_per_question(scores, [1, 2, 4]),
            [[0.25, 0.5, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 5 / 6, 1.0]],
            close_array,
        ),
        check(
            "Test that estimate_pass_at_k_per_question accepts a range of K values",
            lambda: lab.estimate_pass_at_k_per_question(scores, range(1, 5)),
            [
                [0.25, 0.5, 0.75, 1.0],
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.5, 5 / 6, 1.0, 1.0],
            ],
            close_array,
        ),
        check(
            "Test that estimate_pass_at_k_per_question gives 1 when K equals the number of samples and one sample is correct",
            lambda: lab.estimate_pass_at_k_per_question(
                np.array([[0, 1, 0]], dtype=bool), [3]
            ),
            [[1.0]],
            close_array,
        ),
    ]
    return results


def run_comparison(lab, base_correct, rl_correct):
    """Run compare_base_to_rl_model with plotting replaced by a recorder."""
    calls = []
    original = lab.plot_minerva_curves

    def record_plot(*args, **kwargs):
        calls.append((args, kwargs))

    lab.plot_minerva_curves = record_plot
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ks, base_curve, rl_curve, crossover_k = lab.compare_base_to_rl_model(
                base_correct, rl_correct, Path("unused-test-plot.png")
            )
    finally:
        lab.plot_minerva_curves = original
    return (
        list(ks),
        np.asarray(base_curve, dtype=float),
        np.asarray(rl_curve, dtype=float),
        crossover_k,
        calls,
    )


def curve_value(ks, curve, k):
    return float(curve[ks.index(k)])


def crossover_is_first_base_lead(result):
    ks, base_curve, rl_curve, crossover_k, _ = result
    if crossover_k not in ks:
        return False
    j = ks.index(crossover_k)
    return base_curve[j] > rl_curve[j] and all(
        base_curve[i] <= rl_curve[i] for i in range(j)
    )


def todo_6(lab):
    """TODO 6: compare_base_to_rl_model"""
    # RL always solves question 0 and never question 1. Base solves each one
    # in one of four samples. RL leads at K=1, base leads at K=4.
    base_correct = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=bool)
    rl_correct = np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=bool)
    all_correct = np.ones((2, 4), dtype=bool)

    def comparison():
        return run_comparison(lab, base_correct, rl_correct)

    results = [
        check(
            "Test that compare_base_to_rl_model picks K values that start at 1 and end at the number of samples per question",
            lambda: (comparison()[0][0], comparison()[0][-1]),
            (1, 4),
        ),
        check(
            "Test that compare_base_to_rl_model returns one value per K in each pass@K curve",
            lambda: (len(comparison()[1]), len(comparison()[2]))
            == (len(comparison()[0]),) * 2,
            True,
        ),
        check(
            "Test that the pass@K curves at K=1 equal the mean correctness of each model",
            lambda: [
                curve_value(comparison()[0], comparison()[1], 1),
                curve_value(comparison()[0], comparison()[2], 1),
            ],
            [0.25, 0.5],
            close_array,
        ),
        check(
            "Test that the pass@K curves at the largest K equal the fraction of questions each model ever solves",
            lambda: [
                curve_value(comparison()[0], comparison()[1], 4),
                curve_value(comparison()[0], comparison()[2], 4),
            ],
            [1.0, 0.5],
            close_array,
        ),
        check(
            "Test that the crossover K is the first K where the base model's pass@K is higher than the RL model's",
            lambda: crossover_is_first_base_lead(comparison()),
            True,
        ),
        check(
            "Test that the crossover K is None when the base model never leads",
            lambda: run_comparison(lab, base_correct, all_correct)[3],
            None,
        ),
        check(
            "Test that the crossover K is 1 when the base model already leads at K=1",
            lambda: run_comparison(lab, rl_correct, base_correct)[3],
            1,
        ),
    ]
    return results


TODOS = {
    1: ("vote", todo_1),
    2: ("evaluate_sample_budget", todo_2),
    5: ("estimate_pass_at_k_per_question", todo_5),
    6: ("compare_base_to_rl_model", todo_6),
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
