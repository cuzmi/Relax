"""End-to-end check of the reward worker timeout with the real RewardWorker
pool.

A local Ray cluster, 4 real RewardWorker actors, rm_type="math". One batch of
32 answers holds a single answer that hangs sympy (\\boxed{9**9**9} against
\\frac{1}{3}). Prints how long the batch takes, the rewards, and whether the
pool still grades a normal batch afterwards.

Usage: PYTHONPATH=<relax checkout> python e2e_timeout_demo.py <limit_seconds>
"""

import asyncio
import os
import sys
import tempfile
import time
from types import SimpleNamespace


def main() -> None:
    limit = float(sys.argv[1])
    import ray

    import relax.engine.rewards as rw
    from relax.utils.types import Sample

    print(f"relax.engine.rewards from {rw.__file__}")
    print(f"timeout constant present: {hasattr(rw, 'REWARD_TIMEOUT_SECONDS')}", flush=True)

    runtime_dir = tempfile.mkdtemp(prefix="ray-", dir="/tmp")
    ray.init(address="local", num_cpus=8, num_gpus=0, include_dashboard=False, _temp_dir=runtime_dir)

    # How long a fresh worker takes to start, and its first grade (imports sympy).
    probe = rw.RewardWorker.remote()
    t0 = time.monotonic()
    ray.get(probe.__ray_ready__.remote())
    t1 = time.monotonic()
    ray.get(probe.compute.remote("math", "\\boxed{1}", "1"))
    t2 = time.monotonic()
    print(f"fresh RewardWorker: start {t1 - t0:.2f}s, first grade {t2 - t1:.2f}s", flush=True)
    ray.kill(probe)

    args = SimpleNamespace(
        rm_type="math",
        custom_rm_path=None,
        reward_max_concurrency=64,
        reward_num_workers=4,
        rm_url=None,
        reward_key=None,
        rm_type_infer=False,
        rm_type_fallback=None,
        disable_eval_async_judge=False,
        defer_reward_to_post_process=False,
    )
    label = "\\frac{1}{3}"
    normal = []
    for i in range(31):
        answer = ["\\frac{1}{3}", "1/3", "\\frac{1}{4}", "0.5"][i % 4]
        normal.append(Sample(response=f"Step {i}. The answer is \\boxed{{{answer}}}.", label=label, metadata={}))
    expected = [1, 1, 0, 0] * 8
    hang = Sample(response="The answer is \\boxed{9**9**9}.", label=label, metadata={})
    batch = normal[:15] + [hang] + normal[15:]

    async def run() -> None:
        t0 = time.monotonic()
        warm = await rw.batched_async_rm(args, normal)
        print(f"warm-up batch of 31 normal answers: {time.monotonic() - t0:.2f}s, correct={warm == expected[:31]}")

        t0 = time.monotonic()
        try:
            rewards = await asyncio.wait_for(rw.batched_async_rm(args, batch), timeout=limit)
        except asyncio.TimeoutError:
            print(f"batch with the hanging answer: NOT finished after {limit:.0f}s", flush=True)
            return
        took = time.monotonic() - t0
        others = rewards[:15] + rewards[16:]
        print(f"batch with the hanging answer: finished in {took:.1f}s")
        print(f"  hanging answer scored {rewards[15]!r}; other 31 correct={others == expected[:31]}")

        t0 = time.monotonic()
        again = await asyncio.wait_for(rw.batched_async_rm(args, normal), timeout=120)
        print(f"next batch of 31 normal answers: {time.monotonic() - t0:.2f}s, correct={again == expected[:31]}")

    asyncio.run(run())
    sys.stdout.flush()
    os._exit(0)  # the unfixed run leaves a worker spinning; do not wait for it


if __name__ == "__main__":
    main()
