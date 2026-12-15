from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import glob
import numpy as np

LOG_DIR = "logs/rsl_rl/openarm_reach/2026-11-20_10-15-33"

event_files = glob.glob(LOG_DIR + "/events.out.tfevents.*")

if not event_files:
    print("No TensorBoard event file found.")
    raise SystemExit

ea = EventAccumulator(LOG_DIR)
ea.Reload()

print("\n===== Available Scalar Tags =====")
tags = ea.Tags().get("scalars", [])
for tag in tags:
    print(tag)

keywords = [
    "reward",
    "position_error",
    "orientation_error",
    "value_function",
    "surrogate",
    "entropy",
]

print("\n===== Training Statistics =====")

for tag in tags:
    if not any(k in tag.lower() for k in keywords):
        continue

    events = ea.Scalars(tag)

    if not events:
        continue

    values = np.array([e.value for e in events], dtype=float)
    steps = np.array([e.step for e in events])

    n = len(values)
    k = max(1, n // 5)

    print(f"\nMetric: {tag}")
    print(f"Samples: {n}")
    print(f"First: {values[0]:.6f} (step {steps[0]})")
    print(f"Last: {values[-1]:.6f} (step {steps[-1]})")
    print(f"Min: {values.min():.6f}")
    print(f"Max: {values.max():.6f}")
    print(f"First 20% mean: {values[:k].mean():.6f}")
    print(f"Last 20% mean: {values[-k:].mean():.6f}")
    print(f"Last 10 mean: {values[-10:].mean():.6f}")

print("\n===== Analysis Finished =====")
