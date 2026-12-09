"""`pop-full` from end to end, on one machine: the bundle, its crops, the form the site serves.

The Mac deletes the machine when the job's status says done, so the whole build has a status
of its own (`Build.whole_job`), written after the last step. A rerun skips a bundle already
sent: its steps after that read only the bucket.
"""

from __future__ import annotations

import logging
from pathlib import Path

from miroir.config import Settings
from miroir.index.cpu_forms import build_forms
from miroir.index.crop_bundle import FULL_CROPS, build_full_crops
from miroir.index.pop_all import POP_FULL, build_on_machine
from miroir.jobs.bulk import JobState, JobStatus, status_key
from miroir.jobs.objects import Bucket, bucket_name, s3_client
from miroir.jobs.scw_bulk import read_status

logger = logging.getLogger(__name__)


def build_full(settings: Settings, work: Path) -> JobStatus:
    """The three steps, then the status the Mac waits for; a failure says so and raises."""
    s3 = s3_client(settings)
    bucket = bucket_name(settings, Bucket.IMAGES)
    status = JobStatus(POP_FULL.whole_job, 0, 1, total=1)

    def write(final: JobStatus) -> None:
        key = status_key(final.job, 0)
        s3.put_object(Bucket=bucket, Key=key, Body=final.to_json().encode())

    try:
        sent = read_status(s3, bucket, POP_FULL.job, 0)
        if sent is not None and sent.state is JobState.DONE:
            logger.info("%s is already sent", POP_FULL.name)
        else:
            build_on_machine(settings, work, POP_FULL)
        build_full_crops(settings)
        build_forms(settings, FULL_CROPS, work / "forms")
    except Exception as err:
        write(status.now(state=JobState.FAILED, note=f"{type(err).__name__}: {err}"[:500]))
        raise
    done = status.now(state=JobState.DONE, done=1)
    write(done)
    return done
