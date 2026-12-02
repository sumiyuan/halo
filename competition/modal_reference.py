"""Run a CPU reference row on Modal against this checkout, not the image's bundled Halo.

From the root of the checkout:
    modal run competition/modal_reference.py             # compare.py run: base_commit vs the checkout
    modal run competition/modal_reference.py --report    # print the result: block for the manifest
"""

import subprocess
from pathlib import Path

import modal

ROW = "qwen3-4b-tokenization-cpu16"
SRC = "/src/halo"  # .git is uploaded too: compare.py exports base_commit from it
SCRATCH = "/mnt/halo"

app = modal.App("halo-reference")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")  # CPU row: no GPU attached
    .entrypoint([])
    .env(
        {
            "HF_HOME": f"{SCRATCH}/hf",
            "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets",
            "TMPDIR": f"{SCRATCH}/tmp",
            "HALO_DATA_ROOT": SCRATCH,
        }
    )
    # Uploaded on every `modal run`, so each run measures the checkout as it is now.
    .add_local_dir(".", SRC, ignore=[".venv", "**/__pycache__", "**/*.log", ".env"])
)

volume = modal.Volume.from_name("halo-reference", create_if_missing=True, version=2)


# The row pins 16 workers and refuses fewer usable CPUs; one spare core keeps the driver off them.
@app.function(image=image, cpu=17.0, memory=64 * 1024, volumes={SCRATCH: volume}, timeout=3 * 3600)
def compare(report: bool) -> None:
    for d in ("hf/datasets", "tmp"):
        Path(SCRATCH, d).mkdir(parents=True, exist_ok=True)
    kit = ["python", "scripts/benchmarks/reference/compare.py"]
    if report:
        cmd = [*kit, "report", f"{SCRATCH}/reference/results/{ROW}"]
    else:
        manifest = Path(SRC, "competition/submission.yaml").read_text()
        base = next(line.split('"')[1] for line in manifest.splitlines() if line.startswith("base_commit:"))
        cmd = [*kit, "run", ROW, "--base", base]
    try:
        subprocess.run(cmd, cwd=SRC, check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(report: bool = False) -> None:
    compare.remote(report)
