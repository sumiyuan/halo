"""Run a CPU reference row, or any command, on Modal against this checkout, not the image's bundled Halo.

From the root of the checkout:
    modal run competition/modal_reference.py                       # compare.py run, then its report
    modal run competition/modal_reference.py --report              # only print the report of the last run
    modal run competition/modal_reference.py --row gpt-oss-20b-tokenization-cpu16   # another preparation row
    modal run competition/modal_reference.py --command "pytest -m cpu tests/cpu/data"   # e.g. tests in the image
    modal run competition/modal_reference.py --gpu H100            # the same on a machine with that GPU type
"""

import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

import modal

ROW = "qwen3-4b-tokenization-cpu16"
SRC = "/src/halo"  # .git is uploaded too: compare.py exports base_commit from it
SCRATCH = "/mnt/halo"

app = modal.App("halo-reference")

# A frozen copy is uploaded: background git activity rewriting .git mid-upload makes Modal abort the build.
checkout = "."
if modal.is_local():
    checkout = tempfile.mkdtemp(prefix="halo-modal-")
    subprocess.run(["rsync", "-a", "--exclude=.venv", "--exclude=__pycache__", "./", checkout], check=True)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")  # CPU row: no GPU attached
    .entrypoint([])
    .env(
        {
            "HF_HOME": f"{SCRATCH}/hf",
            "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets",
            "TMPDIR": f"{SCRATCH}/tmp",
            "HALO_DATA_ROOT": SCRATCH,
            "PYTHONUNBUFFERED": "1",  # child output reaches the Modal log as it is printed
        }
    )
    # Uploaded on every `modal run`, so each run measures the checkout as it is now.
    .add_local_dir(checkout, SRC, ignore=["**/*.log", ".env"])
)

volume = modal.Volume.from_name("halo-reference", create_if_missing=True, version=2)
started = time.monotonic()


def log(message: str) -> None:
    print(f"[modal {time.strftime('%H:%M:%S')} +{time.monotonic() - started:6.0f}s] {message}", flush=True)  # noqa: T201 - the Modal log is the output


def run_step(name: str, cmd: list[str], env: dict[str, str] | None = None) -> int:
    log(f"{name}: {shlex.join(cmd)}")
    began = time.monotonic()
    code = subprocess.run(cmd, cwd=SRC, env=env).returncode
    log(f"{name}: exit {code} after {time.monotonic() - began:.0f}s")
    return code


# The row pins 16 workers and refuses fewer usable CPUs; one spare core keeps the driver off them.
@app.function(image=image, cpu=17.0, memory=64 * 1024, volumes={SCRATCH: volume}, timeout=3 * 3600)
def remote(report_only: bool, command: str, row: str = ROW, base: str = "") -> int:
    log(f"container up: {len(os.sched_getaffinity(0))} usable CPUs, checkout at {SRC}")
    for d in ("hf/datasets", "tmp"):
        Path(SCRATCH, d).mkdir(parents=True, exist_ok=True)
    kit = ["python", "scripts/benchmarks/reference/compare.py"]
    try:
        if command:
            # Local temp and datasets cache: a test's scratch files stay off the shared volume.
            env = {**os.environ, "TMPDIR": "/tmp", "HF_DATASETS_CACHE": "/tmp/hf_datasets"}
            # The tests' port pool sits below the ephemeral range, which Modal starts at 16000; Linux's default is 32768.
            Path("/proc/sys/net/ipv4/ip_local_port_range").write_text("32768 60999")
            return run_step("command", ["bash", "-lc", command], env)
        if not report_only:
            manifest = Path(SRC, "competition/submission.yaml").read_text()
            # --base compares against another commit, e.g. the previous head to time one change alone.
            base = base or next(
                line.split('"')[1] for line in manifest.splitlines() if line.startswith("base_commit:")
            )
            head = subprocess.run(
                ["git", "-c", f"safe.directory={SRC}", "rev-parse", "--short", "HEAD"],
                cwd=SRC,
                capture_output=True,
                text=True,
            ).stdout.strip()
            # The upload drops symlinks, which the kit's provenance would record as a modified head.
            subprocess.run(
                ["git", "-c", f"safe.directory={SRC}", "checkout", "--", ".claude/skills", ".agents/skills"], cwd=SRC
            )
            log(f"benchmark {row}: base {base[:12]} vs head {head or '?'}")
            log("each launch: data check, a cold tokenize of 100k FineWeb-Edu rows on 16 pinned CPUs, then a digest")
            code = run_step("compare run", [*kit, "run", row, "--base", base])
            if code:
                return code
        return run_step("compare report", [*kit, "report", f"{SCRATCH}/reference/results/{row}"])
    finally:
        volume.commit()
        log("results saved to the halo-reference volume")


@app.local_entrypoint()
def main(report: bool = False, command: str = "", row: str = ROW, base: str = "", gpu: str = "") -> None:
    log("checkout uploaded; waiting for a container")
    # A CPU row leaves the GPU idle; it only names the machine type run.hardware records.
    fn = remote.with_options(gpu=gpu) if gpu else remote
    code = fn.remote(report, command, row, base)
    log(f"done, exit {code}")
    if code:
        raise SystemExit(code)
