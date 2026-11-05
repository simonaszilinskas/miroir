"""Why a closed record is closed, read from a bundle's `rights.parquet`.

The file, beside the bundle's other files, lists closed records only (`ref`, `rights`). A record
it leaves out whose image may not go out (`miroir.web.publishable`) counts as unknown, like a
value this code does not know. A bundle without the file says nothing, as before the dump.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from miroir.web.publishable import PUBLISHABLE_FILE, Publishable, read_publishable

RIGHTS_FILE = "rights.parquet"
UNKNOWN = "unknown"
RIGHTS_LABELS = {
    "forbidden": "Reproduction interdite",
    "reserved": "Tous droits réservés",
    "permission": "Reproduction soumise à autorisation",
    "no_diffusion": "Diffusion non autorisée",
    UNKNOWN: "Droits non renseignés",
}


@dataclass(frozen=True, slots=True)
class Rights:
    closed: Mapping[str, str]
    """Reason by record ref."""
    publishable: Publishable

    def label(self, ref: str, image_ids: Iterable[str]) -> str | None:
        """Why the record with these images is closed, in the visitor's words; None if open."""
        reason = self.closed.get(ref)
        if reason is not None:
            return RIGHTS_LABELS.get(reason, RIGHTS_LABELS[UNKNOWN])
        if all(self.publishable.allows(i) for i in image_ids):
            return None
        return RIGHTS_LABELS[UNKNOWN]


def read_rights(directory: Path) -> Rights | None:
    path = directory / RIGHTS_FILE
    if not path.exists():
        return None
    table = pq.read_table(path, columns=["ref", "rights"]).to_pydict()  # pyright: ignore[reportUnknownMemberType]
    closed = dict(zip(table["ref"], table["rights"], strict=True))
    return Rights(closed, read_publishable(directory / PUBLISHABLE_FILE))
