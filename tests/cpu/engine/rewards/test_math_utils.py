# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the sympy power guard in the rule-based math grader.

The target module is loaded directly from its file path so these tests do not
import the reward package entrypoint and its Ray and aiohttp dependencies.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest


MATH_UTILS_PATH = Path(__file__).resolve().parents[4] / "relax" / "engine" / "rewards" / "math_utils.py"


def _load_math_utils() -> ModuleType:
    spec = importlib.util.spec_from_file_location("math_utils_under_test", MATH_UTILS_PATH)
    assert spec is not None, f"failed to create module spec for {MATH_UTILS_PATH}"
    assert spec.loader is not None, f"failed to create module loader for {MATH_UTILS_PATH}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


math_utils = _load_math_utils()


@pytest.mark.parametrize(
    "expr",
    [
        "(1/3)-(9**9**9)",  # stacked power written with `**`
        "(1/3)-(9^+9^9)",  # a sign between `^` and the stacked exponent
        "(1/3)-(9**-(9**9))",  # a sign before a bracketed stacked exponent
        "(1/3)-(9**(9)**9)",  # a bracketed exponent raised again: 9**((9)**9)
        "(1/3)-(9**999999999)",  # an exponent of three or more digits written with `**`
    ],
)
def test_math_utils_should_allow_eval_rejects_huge_powers(expr: str) -> None:
    assert not math_utils.should_allow_eval(expr)


@pytest.mark.parametrize(
    "given,ground_truth",
    [
        ("2**10/3", r"\frac{1024}{3}"),
        ("2**(-10)", r"\frac{1}{1024}"),
        ("x**(1/2)", r"\sqrt{x}"),
        ("2x/(1+x^2)^2", r"\frac{2x}{(x^2+1)^2}"),  # a squared bracket is not a stacked power
    ],
)
def test_math_utils_grade_answer_sympy_still_grades_small_powers(given: str, ground_truth: str) -> None:
    assert math_utils.grade_answer_sympy(given, ground_truth)


def test_math_utils_huge_power_answer_is_graded_without_hanging() -> None:
    # Before the guard covered `**`, this call evaluated 9**(9**9) and did not return within a
    # minute, so it runs in a child process that is killed at the timeout instead of stalling pytest.
    script = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('math_utils_under_test', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "print(module.grade_answer_verl(r'The answer is \\boxed{9**9**9}.', r'\\frac{1}{3}'))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(MATH_UTILS_PATH)],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
