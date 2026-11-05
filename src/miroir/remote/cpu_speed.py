# pyright: basic, reportMissingImports=false, reportMissingModuleSource=false
"""How fast the models run on a machine without a GPU (`miroir scw cpu-speed-run`).

Real stored files, the repo's own encoders (`miroir.remote.models`) and crop cutter
(`miroir.remote.crop_embed.cut`), float32 as the site runs on a CPU. Each step has a time box,
so the machine's cost stays bounded, and what is known is written after each step, so a
failure keeps the rest. `miroir.jobs.cpu_speed` starts it and reads the result.
"""

from __future__ import annotations

import io
import json
import logging
import os
import random
import resource
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage

from miroir.config import WEIGHTS_MOUNT, Settings
from miroir.jobs.bulk import FULL_PREFIX, JobState, JobStatus, status_key
from miroir.jobs.cpu_speed import BOX_S, FILES, JOB, OUT_KEY, READ_TRIALS
from miroir.jobs.crop_embed import GRID
from miroir.jobs.objects import Bucket, bucket_name, download_tree, listing, s3_client
from miroir.jobs.remote_spec import OPTIONS
from miroir.parallel import bounded_map, process_map
from miroir.remote.crop_embed import CUTTERS, cut_job, read_file
from miroir.remote.models import MegaLocEncoder, SentenceEncoder
from miroir.remote.preprocess import IMAGENET_MEAN, IMAGENET_STD

logger = logging.getLogger(__name__)

BATCH = 32
BUNDLE = "pop-all-crops"
WIDTH = 8448
HEADER = 128


def memory_gb() -> float:
    """The process's memory now, in GB (Linux)."""
    fields = Path("/proc/self/status").read_text().split("VmRSS:")[1].split()
    return round(int(fields[0]) / 1e6, 2)


def peak_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)


def timed_batches(run, items: list, box_s: float) -> dict[str, float]:
    """`run` on batches of `items` until the box closes; items a second."""
    start = time.monotonic()
    done = 0
    for at in range(0, len(items), BATCH):
        run(items[at : at + BATCH])
        done += len(items[at : at + BATCH])
        if time.monotonic() - start > box_s:
            break
    took = time.monotonic() - start
    return {"items": done, "seconds": round(took, 1), "per_second": round(done / took, 2)}


def one_photo(run, images: list, repeats: int = 6) -> list[float]:
    """Seconds for one photo at a time, as a search asks; the first warms up."""
    out = []
    for image in images[:repeats]:
        start = time.monotonic()
        run([image])
        out.append(round(time.monotonic() - start, 2))
    return out


def megaloc_pixels(model: MegaLocEncoder):
    """uint8 windows to vectors, as `crop_embed.Megaloc` does it, in float32 on the CPU."""
    mean = torch.from_numpy(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.from_numpy(IMAGENET_STD).view(1, 3, 1, 1)

    @torch.inference_mode()
    def run(windows: list) -> None:
        block = torch.from_numpy(np.stack(windows)).permute(0, 3, 1, 2).float() / 255.0
        model.model((block - mean) / std).float().numpy()

    return run


def bucket_reads(settings: Settings, trials) -> dict[str, float]:
    """Seconds to read random whole crops from the bucket inside Paris: what a search would
    wait with no block volume. `trials`: (crops, threads)."""
    bucket = bucket_name(settings, Bucket.INDEX)
    s3 = s3_client(settings, connections=max(t for _, t in trials) + 8)
    body = s3.get_object(Bucket=bucket, Key=f"{BUNDLE}/crops_whole.json")["Body"].read()
    pieces = json.loads(body)
    starts = np.asarray([p["start"] for p in pieces], np.int64)
    names = [p["piece"] for p in pieces]
    rng = random.Random(1)
    total = 19_376_523

    def read(row: int) -> None:
        k = int(np.searchsorted(starts, row, side="right") - 1)
        begin = HEADER + (row - int(starts[k])) * WIDTH
        s3.get_object(
            Bucket=bucket,
            Key=f"{BUNDLE}/crops_whole/{names[k]}.npy",
            Range=f"bytes={begin}-{begin + WIDTH - 1}",
        )["Body"].read()

    out: dict[str, float] = {}
    for crops, threads in trials:
        rows = [rng.randrange(total) for _ in range(crops)]
        start = time.monotonic()
        list(bounded_map(read, rows, workers=threads))
        out[f"{crops} crops, {threads} threads"] = round(time.monotonic() - start, 2)
        logger.info("%s", out)
    return out


def _cpu_facts() -> str:
    text = Path("/proc/cpuinfo").read_text().splitlines()
    name = next((line for line in text if line.startswith("model name")), "")
    flags = next((line for line in text if line.startswith("flags")), "").split()
    wide = [f for f in flags if f.startswith(("avx512", "amx", "avx_vnni"))]
    return f"{name}; {' '.join(sorted(wide))}"


def run_cpu_speed(settings: Settings) -> None:  # noqa: PLR0915
    s3 = s3_client(settings, connections=64)
    bucket = bucket_name(settings, Bucket.IMAGES)
    status = JobStatus(JOB, 0, 1)
    result: dict[str, object] = {
        "cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "cpu": _cpu_facts(),
    }

    def save(note: str, state: JobState = JobState.RUNNING) -> None:
        nonlocal status
        s3.put_object(Bucket=bucket, Key=OUT_KEY, Body=json.dumps(result, indent=1).encode())
        status = status.now(note=note, state=state)
        s3.put_object(Bucket=bucket, Key=status_key(JOB, 0), Body=status.to_json().encode())
        logger.info("%s: %s", note, result)

    try:
        save("weights")
        start = time.monotonic()
        download_tree(s3, bucket_name(settings, Bucket.WEIGHTS), Path(WEIGHTS_MOUNT))
        result["weights_s"] = round(time.monotonic() - start, 1)
        save("reading files")
        keys = islice(listing(s3, bucket, f"{FULL_PREFIX}/00/"), FILES)
        ids = [Path(k.key).stem for k in keys]
        start = time.monotonic()
        files = [
            data
            for data in bounded_map(lambda i: read_file(s3, bucket, i), ids, workers=32)
            if isinstance(data, bytes)
        ]
        result["files"] = len(files)
        result["read_s"] = round(time.monotonic() - start, 1)
        images = [PILImage.open(io.BytesIO(d)).convert("RGB") for d in files]
        result["memory_before_models_gb"] = memory_gb()
        save("cutting")
        start = time.monotonic()
        jobs = [("p", str(n), d, GRID) for n, d in enumerate(files[: FILES // 3])]
        windows = [
            w
            for _, _, cut in process_map(cut_job, jobs, workers=CUTTERS)
            if isinstance(cut, np.ndarray)
            for w in cut
        ]
        took = time.monotonic() - start
        result["cut_crops_per_second"] = round(len(windows) / took, 1)
        save("MegaLoc")
        megaloc = MegaLocEncoder(OPTIONS["A3-megaloc-322"])
        result["memory_with_megaloc_gb"] = memory_gb()
        result["megaloc_one_photo_s"] = one_photo(megaloc.encode, images)
        result["megaloc_crops"] = timed_batches(megaloc_pixels(megaloc), windows, BOX_S)
        save("MegaLoc whole photos")
        result["megaloc_photos"] = timed_batches(megaloc.encode, images, BOX_S)
        result["peak_after_megaloc_gb"] = peak_gb()
        save("reads")
        result["bucket_reads_s"] = bucket_reads(settings, READ_TRIALS)
        del windows
        save("EmbeddingGemma 2")
        a7 = SentenceEncoder(OPTIONS["A7-embeddinggemma-2-512"])
        result["memory_with_both_gb"] = memory_gb()
        result["a7_one_photo_s"] = one_photo(a7.encode, images)
        result["a7_photos"] = timed_batches(a7.encode, images, BOX_S)
        result["peak_gb"] = peak_gb()
        save("done", JobState.DONE)
    except Exception as err:
        result["error"] = f"{type(err).__name__}: {err}"[:500]
        save("failed", JobState.FAILED)
        raise
