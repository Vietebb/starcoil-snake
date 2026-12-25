"""Train STARCOIL's agent on a Modal L4, or smoke-test the pipeline on this machine.

    python rl/modal_train.py --local-smoke     # 200 CPU steps, never contacts Modal
    modal run rl/modal_train.py                # full run, writes public/ai and the fixture

``modal run rl/modal_train.py --local-smoke`` also works and calls no remote function,
but the Modal CLI itself still opens an app, so prefer plain ``python`` for a smoke run.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import modal

RL_DIR = Path(__file__).resolve().parent
REPO_ROOT = RL_DIR.parent
# Running this file directly puts rl/ on the path rather than the repository root.
# Inside the container the package lives next to this file and is importable already.
if (REPO_ROOT / "rl" / "env.py").exists() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SMOKE_DIR = REPO_ROOT / "rl" / "checkpoints" / "smoke"
MANIFEST_FILE = "public/ai/manifest.json"
FIXTURE_FILE = "tests/fixtures/cnn-parity.json"

app = modal.App("starcoil-rl-trainer")
model_volume = modal.Volume.from_name("starcoil-rl-models", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.7.1", "numpy==2.2.6")
# Listed one by one so a virtual environment inside rl/ is never uploaded.
for _module in ("__init__.py", "env.py", "parity.py", "model.py", "ppo.py"):
    image = image.add_local_file(str(RL_DIR / _module), f"/root/rl/{_module}")


def package_artifacts(result) -> dict:
    """Lay out a training result as ``{repository path: file bytes}``."""
    from rl.model import build_parity_fixture

    fixture = build_parity_fixture(result.master)
    files = {f"public/ai/{name}": data for name, data in result.checkpoints.items()}
    files[MANIFEST_FILE] = (json.dumps(result.manifest, indent=2) + "\n").encode("utf-8")
    files[FIXTURE_FILE] = (json.dumps(fixture, separators=(",", ":")) + "\n").encode("utf-8")
    return files


def write_artifacts(files: dict, root: Path) -> None:
    for relative, data in sorted(files.items()):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        print(f"  {target}  {len(data) / 1024:,.0f} KB")


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=16384,
    timeout=1800,
    volumes={"/models": model_volume},
)
def train_remote(total_steps: int, seed: int) -> dict:
    import torch

    from rl.ppo import PPOConfig, train

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    run_dir = Path("/models") / time.strftime("run-%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    def persist(file_name: str, weights: bytes) -> None:
        (run_dir / file_name).write_bytes(weights)
        model_volume.commit()

    print(f"Training on {torch.cuda.get_device_name(0)}, saving to {run_dir}", flush=True)
    result = train(PPOConfig(total_steps=total_steps, seed=seed), torch.device("cuda"), persist)
    files = package_artifacts(result)
    write_artifacts(files, run_dir)
    (run_dir / "history.json").write_text(json.dumps(result.history, indent=2))
    model_volume.commit()
    return files


def run_local_smoke(seed: int = 7) -> None:
    """Exercise env, PPO, evaluation and export end to end with 200 steps on the CPU."""
    import torch

    from rl.ppo import PPOConfig, train

    config = PPOConfig(
        total_steps=200,
        num_envs=4,
        rollout_steps=25,
        minibatch_size=50,
        ppo_epochs=2,
        early_steps=100,
        learning_steps=200,
        eval_every=100,
        eval_games=2,
        eval_max_ticks=200,
        max_seconds=300.0,
        seed=seed,
    )
    started = time.monotonic()
    result = train(config, torch.device("cpu"))
    print(f"Smoke run finished in {time.monotonic() - started:.1f}s. Wrote:")
    write_artifacts(package_artifacts(result), SMOKE_DIR)
    print("These weights are untrained test output; public/ai was not touched.")


@app.local_entrypoint()
def main(local_smoke: bool = False, total_steps: int = 10_000_000, seed: int = 7) -> None:
    if local_smoke:
        run_local_smoke(seed)
        return
    files = train_remote.remote(total_steps, seed)
    print("Training finished. Wrote:")
    write_artifacts(files, REPO_ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-smoke", action="store_true", help="run 200 CPU steps locally")
    parser.add_argument("--seed", type=int, default=7)
    arguments = parser.parse_args()
    if not arguments.local_smoke:
        parser.error("use --local-smoke here, or `modal run rl/modal_train.py` for the full run")
    run_local_smoke(arguments.seed)
