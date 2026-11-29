"""Backfill and follow a trainer's metrics.jsonl in a separate W&B process."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import time

import wandb


METRICS = {
    "loss": ("loss", "motion_loss", "root_loss", "body_loss", "hand_loss",
             "hand_state_loss", "hand_transition_loss"),
    "gradients": ("grad_control", "grad_hand"),
    "learning_rate": ("lr_adapter", "lr_kimodo", "lr_vl_adapter"),
    "performance": ("s_per_step", "data_s_per_step", "gpu_peak_memory_gb"),
}


def metric_payload(row):
    metrics = {"train_step": int(row["step"])}
    for group, names in METRICS.items():
        for name in names:
            value = row.get(name)
            if type(value) in (int, float) and math.isfinite(value):
                metrics[f"{group}/{name}"] = value
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--project", default="Kimodo-Policy")
    parser.add_argument("--entity")
    parser.add_argument("--id", required=True, help="Use the same ID when restarting the exporter.")
    parser.add_argument("--trainer-exit-file", type=Path)
    parser.add_argument("--once", action="store_true", help="Upload the current history and exit.")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    config = json.loads((run_dir / "config.json").read_text())
    max_steps = int(config["main"]["max_steps"])
    state_dir = run_dir / "wandb_sync"
    state_dir.mkdir(exist_ok=True)
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    settings = wandb.Settings(disable_git=True, disable_code=True, x_disable_stats=True,
                              x_disable_meta=True, console="off")
    with (state_dir / "exporter.lock").open("a") as lock, (run_dir / "metrics.jsonl").open() as source:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with wandb.init(project=args.project, entity=args.entity, name=run_dir.name, id=args.id,
                        resume=None if os.environ.get("WANDB_MODE") == "offline" else "allow",
                        dir=str(state_dir), settings=settings) as run:
            run.define_metric("train_step")
            run.define_metric("*", step_metric="train_step")
            print(f"W&B run: {run.url or run.id}", flush=True)
            last_step = -1
            while not stopping:
                # Decide before draining so a concurrent final write is included.
                trainer_exited = args.trainer_exit_file and args.trainer_exit_file.exists()
                previous_step = last_step
                while not stopping:
                    offset = source.tell()
                    line = source.readline()
                    if not line.endswith("\n"):
                        source.seek(offset)
                        break
                    row = json.loads(line)
                    step = int(row["step"])
                    if step > last_step and step >= run.step:
                        run.log(metric_payload(row), step=step)
                    last_step = max(last_step, step)
                if last_step != previous_step:
                    print(f"Processed metrics through training step {last_step}", flush=True)
                if last_step >= max_steps or args.once or trainer_exited:
                    break
                time.sleep(10)


if __name__ == "__main__":
    main()
