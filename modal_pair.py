"""Run one pair's pipeline on a Modal H100 in separately launched, separately capped stages.

    probe : 02_probe_r2.py -> <output_dir>/probe_r2_n500.pt + text report       (~25 min)
    fit   : all-heads k=1 and k=8 mappers + held-out R^2                         (~25 min)
    eval  : HellaSwag for zero-copy and the k=8 mapper only                      (~50 min)

Built for 8B -> 32B (configs/qwen3_8b_to_32b.yaml) on a small credit budget. The eval
stage skips standalone and oracle: the target is the same Qwen3-32B as 14B -> 32B, whose
standalone (0.8272) and oracle (0.8264) HellaSwag scores are in
results/qwen3_14b_to_32b/eval_tasks.json. k=1 is fitted but not scored, to save credit.

Safeguards against running out of credit mid-stage:
  * each stage has its own hard timeout, so one stage can't drain the account
  * the volume is committed every 2 min, so a killed container loses at most ~2 min of
    written output (mappers, eval_tasks.partial.json); 07_eval_tasks.py resumes from the
    partial file on a rerun

    modal deploy modal_pair.py
    modal run modal_pair.py::spawn --stage fit
    modal volume get kv-transfer-cache results/qwen3_8b_to_32b results/

Model weights are cached on the kv-transfer-cache volume (hf/). Calibration and benchmark
KV stores go to the container's local disk and are discarded; each stage that needs them
recaptures them (~7 min for the calibration set).
"""

import modal

app = modal.App("kv-transfer-pair")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.51",
        "accelerate>=0.26",
        "datasets>=2.20",
        "safetensors>=0.4",
        "pyyaml>=6.0",
        "numpy>=1.26",
        "tqdm>=4.66",
        "pytest>=8.0",
    )
    .add_local_dir(".", remote_path="/repo", copy=True,
                   ignore=[".git", ".venv", "results", "logs", "__pycache__", "*.pyc", ".DS_Store"])
)
volume = modal.Volume.from_name("kv-transfer-cache", create_if_missing=True)

GPU = "H100"
CONFIG = "configs/qwen3_8b_to_32b.yaml"
TIMEOUT_MIN = {"probe": 60, "fit": 40, "eval": 70}


def _stage(config: str, steps):
    """Point the pair's output_dir at the volume, commit it every 2 min while `steps(run,
    out)` runs, and once more at the end (also on failure or timeout-triggered exit)."""
    import os
    import subprocess
    import sys
    import threading
    import time

    import yaml

    out = yaml.safe_load(open(f"/repo/{config}"))["output_dir"]   # e.g. results/qwen3_8b_to_32b
    env = {**os.environ, "HF_HOME": "/cache/hf", "PYTHONPATH": "/repo/src",
           "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}

    def run(*args):
        print(f"\n$ {' '.join(args)}", flush=True)
        t0 = time.time()
        r = subprocess.run(args, cwd="/repo", env=env)
        print(f"  ({(time.time() - t0) / 60:.1f} min, exit {r.returncode})", flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"{args[1]} failed with exit {r.returncode}")

    # results/ is local disk (KV stores land in results/kv); only the pair's output
    # directory points at the volume.
    os.makedirs("/repo/results", exist_ok=True)
    os.makedirs(f"/cache/{out}", exist_ok=True)
    if not os.path.exists(f"/repo/{out}"):
        os.symlink(f"/cache/{out}", f"/repo/{out}")

    stop = threading.Event()

    def commit_loop():
        while not stop.wait(120):
            volume.commit()

    threading.Thread(target=commit_loop, daemon=True).start()
    try:
        run(sys.executable, "-m", "pytest", "tests/", "-q", "-m", "not slow")
        steps(run, out)
    finally:
        stop.set()
        volume.commit()
    print(f"\n=== done. Fetch with: modal volume get kv-transfer-cache {out} results/ ===")


def _probe(run, out):
    import os
    import subprocess
    import sys

    run(sys.executable, "scripts/02_probe_r2.py", "--config", CONFIG, "--device", "cuda")
    report = subprocess.run([sys.executable, "scripts/04_report_probe.py", f"{out}/probe_r2_n500.pt"],
                            cwd="/repo", capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": "/repo/src"})
    print(report.stdout, report.stderr)
    open(f"/repo/{out}/probe_report_n500.txt", "w").write(report.stdout)


def _fit(run, out):
    import sys

    # Mappers go to <out>/mappers on the volume. The held-out refit's mappers are only a
    # by-product (the numbers go to <out>/heldout_r2.json), so they stay on local disk.
    run(sys.executable, "scripts/03_fit.py", "--config", CONFIG, "--device", "cuda",
        "--k", "1", "8", "--all-heads")
    run(sys.executable, "scripts/03_fit.py", "--config", CONFIG, "--device", "cuda",
        "--k", "1", "8", "--all-heads", "--holdout-shards", "2", "--outdir", "/tmp/mappers_heldout")


def _eval(run, out):
    import sys

    run(sys.executable, "scripts/07_eval_tasks.py", "--config", CONFIG, "--device", "cuda",
        "--tasks", "hellaswag", "--mappers", f"{out}/mappers/mapper_k8_lam0.01_allheads.pt",
        "--only", "zero_copy", "mapper_k8_lam0.01_allheads")


STEPS = {"probe": _probe, "fit": _fit, "eval": _eval}


@app.function(image=image, gpu=GPU, volumes={"/cache": volume}, timeout=TIMEOUT_MIN["probe"] * 60)
def run_probe(config: str = CONFIG):
    _stage(config, _probe)


@app.function(image=image, gpu=GPU, volumes={"/cache": volume}, timeout=TIMEOUT_MIN["fit"] * 60)
def run_fit(config: str = CONFIG):
    _stage(config, _fit)


@app.function(image=image, gpu=GPU, volumes={"/cache": volume}, timeout=TIMEOUT_MIN["eval"] * 60)
def run_eval(config: str = CONFIG):
    _stage(config, _eval)


@app.local_entrypoint()
def spawn(stage: str = "fit"):
    """Fire-and-forget one stage on the DEPLOYED app (see modal_run.py's spawn_check for why)."""
    if stage not in STEPS:
        raise SystemExit(f"--stage must be one of {sorted(STEPS)}")
    print(f"GPU: {GPU}  |  stage: {stage}  |  {CONFIG}  |  hard timeout: {TIMEOUT_MIN[stage]} min")
    call = modal.Function.from_name(app.name, f"run_{stage}").spawn()
    print(f"Spawned, call id: {call.object_id}")
    print("Follow with: modal container list, then modal container logs <ta-...>")
