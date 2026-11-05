"""What the models and the bucket do on a Scaleway machine without a GPU: one short paid run.

The Mac starts one machine (`CPU_MACHINE`), which installs the model libraries, runs
`miroir.remote.cpu_speed`, and is deleted. The steps have time boxes, so the whole stays under
about 30 minutes of machine. The result lands in eval/results/R3/SL-cpu-speed.json.
"""

from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from miroir.config import Settings, eval_result_path
from miroir.jobs.objects import Bucket, bucket_name, s3_client
from miroir.jobs.remote_spec import MODEL_LIBRARIES

if TYPE_CHECKING:
    from miroir.jobs.scaleway import Machine
    from miroir.jobs.scw_bulk import Launch
    from miroir.jobs.scw_run import Shell

logger = logging.getLogger(__name__)

JOB = "cpu-speed"
OUT_KEY = f"{JOB}/result.json"
#: Stored files read; a third of them are cut into crops.
FILES = 1000
#: Longest each timed step runs.
BOX_S = 240.0
#: (crops, threads) read from the bucket.
READ_TRIALS = ((1000, 64), (1000, 256), (5000, 256))
TORCH_WHEELS = "https://download.pytorch.org/whl/cpu"
CPU_MACHINE = "POP2-8C-32G"
CPU_EUR_PER_HOUR = 0.30
#: Fixed so a run can never pass the job's €0.30: 50 minutes of machine would.
MAX_HOURS = 0.5


def speed_launch(settings: Settings) -> Launch:
    from miroir.jobs.scw_bulk import (  # noqa: PLC0415
        SETUP_TIMEOUT_S,
        VENV,
        Launch,
        cpu_setup,
        start_cpu_process,
        start_watch,
    )
    from miroir.jobs.scw_run import REMOTE_ROOT, WORKER_LIBRARIES  # noqa: PLC0415

    def start(shell: Shell, machine: Machine) -> None:
        cpu_setup(shell, settings)
        pins = "\n".join((*MODEL_LIBRARIES, *WORKER_LIBRARIES)) + "\n"
        shell.run(f"cat > {REMOTE_ROOT}/build/models.txt", stdin=pins.encode())
        torch_pins = " ".join(p for p in MODEL_LIBRARIES if p.startswith("torch"))
        uv = f"{VENV}/bin/uv pip install -q --python {VENV}/bin/python"
        shell.run(
            f"{uv} --index-url {TORCH_WHEELS} {torch_pins} "
            f"&& {uv} -r {REMOTE_ROOT}/build/models.txt "
            f"&& {uv} --no-deps --reinstall {REMOTE_ROOT}/build",
            timeout=SETUP_TIMEOUT_S,
        )
        start_watch(shell, machine)
        start_cpu_process(
            shell,
            JOB,
            "scw cpu-speed-run",
            {
                "HF_HOME": "/weights/hf",
                "TORCH_HOME": "/weights/torch",
                "PYTHONUNBUFFERED": "1",
            },
        )

    return Launch(
        job=JOB,
        shards=(0,),
        start=start,
        alive="pgrep -fc 'miroir scw [c]pu-speed-run' || true",
        logs=f"tail -n 30 {REMOTE_ROOT}/{JOB}.log",
        probe="free -g | sed -n 2p",
    )


def run_speed(settings: Settings) -> Path:
    """One machine, the measure, the result; deleted whatever happens."""
    from botocore.exceptions import ClientError  # noqa: PLC0415

    from miroir.jobs.scaleway import CPU_IMAGE_LABEL, Offer  # noqa: PLC0415
    from miroir.jobs.scw_bulk import run_unattended  # noqa: PLC0415

    offers = [Offer("fr-par-2", CPU_MACHINE, CPU_EUR_PER_HOUR, CPU_IMAGE_LABEL, 40)]
    s3 = s3_client(settings)
    path = eval_result_path("R3", "SL", "cpu-speed")
    try:
        run_unattended(
            settings, speed_launch(settings), offers=offers, max_hours=MAX_HOURS,
            purpose="cpu speed", poll_s=30.0,
        )  # fmt: skip
    finally:
        with contextlib.suppress(ClientError):  # no machine: nothing was written
            body = s3.get_object(Bucket=bucket_name(settings, Bucket.IMAGES), Key=OUT_KEY)["Body"]
            path.write_text(json.dumps(json.loads(body.read()), indent=1) + "\n")
    return path
