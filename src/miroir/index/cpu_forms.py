"""A bundle made ready for a machine without a GPU: `<bundle>-cpu` beside it in the index bucket.

The bundle stays as it is, so the site keeps serving it until the new one passes. On a CPU
machine, no model, with `miroir scw cpu-forms --index <bundle>`:

1. Every file the new form still reads is copied inside the bucket. `a7.npy`, `a3.npy`, the
   short crops and the int8 whole crops stay behind: `<bundle>-cpu` does not hold them.
2. Those matrices come down and `web.bundle.add_form` makes the int8 scan and both indexes.
3. Each whole-vector piece comes down, is packed in 4 bits and goes up under the same name,
   so `miroir demo crops` mounts its volume and fetches the bundle as for any other.
4. `form.json` goes up last: a bundle with one is taken as finished.
"""

from __future__ import annotations

import io
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from miroir.config import Settings
from miroir.index.crop_bundle import copy_bundle
from miroir.jobs.bulk import JobState, JobStatus, status_key
from miroir.jobs.objects import Bucket, bucket_name, listing, s3_client
from miroir.parallel import process_map
from miroir.web.bundle import add_form, form_for
from miroir.web.crops import (
    COORDS_FILE,
    SCALE_FILE,
    WHOLE_DIR,
    WHOLE_SCALE_FILE,
    pack_rows,
)
from miroir.web.engine import A3_FILE, A7_FILE
from miroir.web.store import A7_SCAN_FILE, A7_SCAN_SCALE_FILE
from miroir.web.vector_index import A3_INDEX_FILE, CROPS_INDEX_FILE, FORM_FILE, write_form

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client

    from miroir.jobs.scaleway import Machine
    from miroir.jobs.scw_bulk import Launch
    from miroir.jobs.scw_run import Shell

logger = logging.getLogger(__name__)

SUFFIX = "-cpu"
#: Files of the bundle the new form neither reads nor serves.
LEFT_BEHIND = (A7_FILE, A3_FILE, COORDS_FILE, SCALE_FILE, WHOLE_SCALE_FILE, f"{WHOLE_DIR}/")
#: The matrices `add_form` reads.
NEEDED = (A7_FILE, A3_FILE, COORDS_FILE, "crops.json")
MADE = (A7_SCAN_FILE, A7_SCAN_SCALE_FILE, A3_INDEX_FILE, CROPS_INDEX_FILE)
PACKERS = 12
#: Threads per index build.
BUILD_THREADS = 15
JOB = "cpu-forms"
READ_TRIES = 6
READ_PAUSE_S = 5.0
BUILD_ROOT = "/data"


def read_body(s3: S3Client, bucket: str, key: str, *, pause_s: float = READ_PAUSE_S) -> bytes:
    """An object's bytes. boto3 retries a request, not a body that stops halfway: on
    2026-11-06 one such read of 7,466 stopped a whole run."""
    from botocore.exceptions import (  # noqa: PLC0415 (the scaleway extra)
        ConnectionClosedError,
        IncompleteReadError,
        ReadTimeoutError,
        ResponseStreamingError,
    )

    stopped = (ReadTimeoutError, ResponseStreamingError, IncompleteReadError, ConnectionClosedError)
    for attempt in range(READ_TRIES):
        try:
            return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        except stopped as err:
            if attempt == READ_TRIES - 1:
                raise
            logger.warning("%s: %s, trying again", key, type(err).__name__)
            time.sleep(pause_s * (attempt + 1))
    msg = "READ_TRIES must be at least 1"
    raise AssertionError(msg)


def npy_rows(start: bytes) -> int:
    """The row count of a `.npy` file, from its first bytes."""
    stream = io.BytesIO(start)
    version = np.lib.format.read_magic(stream)
    read = np.lib.format.read_array_header_1_0
    if version != (1, 0):
        read = np.lib.format.read_array_header_2_0
    return int(read(stream)[0][0])


def made_already(stored: Mapping[str, int], target: str) -> bool:
    """Every index is up. An object appears only once whole, so one that is there is whole."""
    return all(stored.get(f"{target}/{name}", 0) > 0 for name in MADE)


def _rows_of(s3: S3Client, bucket: str, key: str) -> int:
    return npy_rows(s3.get_object(Bucket=bucket, Key=key, Range="bytes=0-255")["Body"].read())


def pack_piece(data: bytes) -> bytes:
    """One `.npy` piece of int8 whole crops as its packed `.npy`."""
    rows = np.load(io.BytesIO(data), allow_pickle=False)
    if rows.dtype != np.int8:
        msg = f"a piece of int8 rows expected, got {rows.dtype}"
        raise ValueError(msg)
    out = io.BytesIO()
    np.save(out, pack_rows(rows), allow_pickle=False)
    return out.getvalue()


@dataclass(frozen=True, slots=True)
class PackJob:
    settings: Settings
    source: str
    target: str
    name: str


def _pack(job: PackJob) -> int:
    s3 = s3_client(job.settings, 2)
    bucket = bucket_name(job.settings, Bucket.INDEX)
    packed = pack_piece(read_body(s3, bucket, f"{job.source}/{WHOLE_DIR}/{job.name}"))
    s3.put_object(Bucket=bucket, Key=f"{job.target}/{WHOLE_DIR}/{job.name}", Body=packed)
    return len(packed)


def pack_whole(settings: Settings, source: str, target: str) -> int:
    """Every whole-vector piece not packed yet, so a rerun goes on where it stopped. Returns
    how many were packed."""
    s3 = s3_client(settings, 8)
    bucket = bucket_name(settings, Bucket.INDEX)
    done = {s.key.rsplit("/", 1)[-1] for s in listing(s3, bucket, f"{target}/{WHOLE_DIR}/")}
    names = [s.key.rsplit("/", 1)[-1] for s in listing(s3, bucket, f"{source}/{WHOLE_DIR}/")]
    todo = [n for n in names if n not in done]
    jobs = [PackJob(settings, source, target, n) for n in todo]
    for n, _ in enumerate(process_map(_pack, jobs, workers=PACKERS)):
        if n % 200 == 0:
            logger.info("packed %d of %d pieces", n, len(jobs))
    return len(jobs)


def build_forms(settings: Settings, source: str, work: Path) -> JobStatus:
    """Steps 1 to 4 of the module doc, on the machine."""
    s3 = s3_client(settings)
    images = bucket_name(settings, Bucket.IMAGES)
    index = bucket_name(settings, Bucket.INDEX)
    target = f"{source}{SUFFIX}"
    status = JobStatus(JOB, 0, 1, total=4)

    def step(**changes: object) -> None:
        nonlocal status
        status = status.now(**changes)
        s3.put_object(Bucket=images, Key=status_key(JOB, 0), Body=status.to_json().encode())
        logger.info("%s", status.line())

    try:
        start = time.monotonic()
        step(note="copying the files the form keeps")
        copy_bundle(s3, index, source, target, leave=LEFT_BEHIND)
        step(done=1, note="the int8 scan and the indexes")
        work.mkdir(parents=True, exist_ok=True)
        stored = {s.key.removeprefix(f"{source}/") for s in listing(s3, index, f"{source}/")}
        if COORDS_FILE in stored and made_already(
            {s.key: s.size for s in listing(s3, index, f"{target}/") if WHOLE_DIR not in s.key},
            target,
        ):
            rows = _rows_of(s3, index, f"{source}/{A7_FILE}")
            form = form_for(rows, _rows_of(s3, index, f"{source}/{COORDS_FILE}"))
            logger.info("the indexes are up already: %s", form)
        else:
            for name in NEEDED:
                if name in stored:
                    s3.download_file(index, f"{source}/{name}", str(work / name))
            form = add_form(work, threads=BUILD_THREADS)
            for name in MADE:
                if (work / name).exists():
                    s3.upload_file(str(work / name), index, f"{target}/{name}")
        if COORDS_FILE in stored:
            step(done=2, note="whole crops in 4 bits")
            packed = pack_whole(settings, source, target)
            logger.info("%d pieces packed", packed)
        write_form(work, form)
        s3.upload_file(str(work / FORM_FILE), index, f"{target}/{FORM_FILE}")
        minutes = (time.monotonic() - start) / 60
        step(done=4, state=JobState.DONE, note=f"{target} ready in {minutes:.0f} min: {form}")
    except Exception as err:
        step(state=JobState.FAILED, note=f"failed: {type(err).__name__}: {err}"[:500])
        raise
    return status


def forms_launch(settings: Settings, source: str) -> Launch:
    from miroir.jobs.scw_bulk import (  # noqa: PLC0415
        Launch,
        cpu_setup,
        start_cpu_process,
        start_watch,
    )
    from miroir.jobs.scw_run import REMOTE_ROOT  # noqa: PLC0415

    def start(shell: Shell, machine: Machine) -> None:
        cpu_setup(shell, settings)
        start_watch(shell, machine)
        start_cpu_process(shell, JOB, f"scw cpu-forms-run --index {source} --work {BUILD_ROOT}")

    return Launch(
        job=JOB,
        shards=(0,),
        start=start,
        alive="pgrep -fc 'miroir scw [c]pu-forms-run' || true",
        logs=f"tail -n 30 {REMOTE_ROOT}/{JOB}.log",
        probe="free -g | sed -n 2p && df -h / | tail -1",
    )


def run_forms(settings: Settings, source: str, *, max_hours: float) -> list[JobStatus]:
    """One CPU machine (16 cores, 32 GB), deleted at the end, whatever happens."""
    from miroir.jobs.scaleway import CPU_OFFERS  # noqa: PLC0415
    from miroir.jobs.scw_bulk import run_unattended  # noqa: PLC0415

    return run_unattended(
        settings, forms_launch(settings, source), offers=CPU_OFFERS, max_hours=max_hours,
        purpose="cpu forms",
    )  # fmt: skip
