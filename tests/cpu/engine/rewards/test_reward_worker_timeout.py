# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""RewardExecutor keeps grading when a reward worker hangs or dies."""

import asyncio
import time
import uuid
from collections.abc import Callable, Iterator
from types import SimpleNamespace

import pytest


try:
    import ray

    from relax.engine import rewards as rewards_module
    from relax.engine.rewards import RewardExecutor
    from relax.utils.types import Sample
except ModuleNotFoundError as exc:
    if exc.name != "ray":
        raise
    pytest.skip("Ray is not installed", allow_module_level=True)


pytestmark = pytest.mark.usefixtures("reward_ray_cluster")

GRADE_TIMEOUT_SECONDS = 2.0
# Longer than the timeout, so a slow worker start must not count as a stuck grade.
WORKER_STARTUP_SECONDS = 3.0
HANG = "hang"
EMPTY_ANSWER_SCORE = -1.0


@ray.remote(num_cpus=0)
class _ScriptedRewardWorker:
    """Stands in for RewardWorker so that a grade can hang on purpose."""

    def __init__(self) -> None:
        time.sleep(WORKER_STARTUP_SECONDS)

    def compute(self, rm_type: str, response: str, label: str, metadata: dict | None = None) -> float:
        if response == HANG:
            time.sleep(3600)
        if response == "":
            return EMPTY_ANSWER_SCORE
        return 1.0 if response == label else 0.0


@pytest.fixture
def make_executor(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[int], RewardExecutor]]:
    monkeypatch.setattr(rewards_module, "RewardWorker", _ScriptedRewardWorker)
    monkeypatch.setattr(rewards_module, "REWARD_TIMEOUT_SECONDS", GRADE_TIMEOUT_SECONDS)
    executors = []

    def make(num_workers: int) -> RewardExecutor:
        executor = RewardExecutor(
            max_concurrency=8, num_workers=num_workers, worker_name_prefix=f"timeout_test_{uuid.uuid4().hex}"
        )
        executors.append(executor)
        return executor

    yield make
    for executor in executors:
        executor.close_workers()


def _args() -> SimpleNamespace:
    return SimpleNamespace(rm_type="math", custom_rm_path=None, rm_type_infer=False, rm_type_fallback=None)


def _sample(response: str) -> Sample:
    return Sample(response=response, label="42", metadata={})


async def test_reward_executor_kills_stuck_grade_and_scores_it_as_empty_answer(make_executor) -> None:
    executor = make_executor(2)
    args = _args()
    await executor._ensure_workers(args)
    stuck_worker = executor._workers[0]

    reward = await asyncio.wait_for(executor.execute(args, _sample(HANG)), timeout=60)

    assert reward == EMPTY_ANSWER_SCORE
    # The stuck process is gone, not just dropped from the pool.
    with pytest.raises(ray.exceptions.RayActorError):
        await asyncio.wait_for(stuck_worker.compute.remote("math", "42", "42"), timeout=30)
    # Both slots, including the replaced one, grade normally again.
    rewards = await asyncio.wait_for(
        asyncio.gather(*(executor.execute(args, _sample(response)) for response in ["42", "42", "7", "7"])),
        timeout=60,
    )
    assert rewards == [1.0, 1.0, 0.0, 0.0]


async def test_reward_executor_resends_samples_queued_behind_stuck_grade(make_executor) -> None:
    executor = make_executor(1)
    args = _args()
    assert await asyncio.wait_for(executor.execute(args, _sample("42")), timeout=60) == 1.0

    # One worker: both normal samples wait in its queue behind the stuck grade.
    rewards = await asyncio.wait_for(
        asyncio.gather(*(executor.execute(args, _sample(response)) for response in [HANG, "42", "7"])),
        timeout=60,
    )

    assert rewards == [EMPTY_ANSWER_SCORE, 1.0, 0.0]


async def test_reward_executor_replaces_worker_that_died_elsewhere(make_executor) -> None:
    executor = make_executor(1)
    args = _args()
    await executor._ensure_workers(args)
    # Another process sharing the named pool killed it, or it crashed.
    dead_worker = executor._workers[0]
    ray.kill(dead_worker)
    with pytest.raises(ray.exceptions.RayActorError):
        await asyncio.wait_for(dead_worker.compute.remote("math", "42", "42"), timeout=30)

    rewards = [await asyncio.wait_for(executor.execute(args, _sample("42")), timeout=60) for _ in range(2)]

    assert rewards == [1.0, 1.0]
