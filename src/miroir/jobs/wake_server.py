"""The wake page: a small always-on machine that powers the demo machine on for a visitor.

This one file runs on the wake machine (`miroir.jobs.wake`), behind Caddy, under systemd, with
the system's Python: standard library only, no `miroir` import. The Mac imports it too, for
`Session` and `Budget`, and tests drive it directly.

A visitor opens the page and gives the site's shared password. The password is compared in
constant time and attempts are rate limited; nothing else powers anything on. The page then
powers the demo machine on, as an L4 only, and shows a waiting page that reloads itself until
the site answers, then sends the visitor there.

Money. The Mac's ledger stays the record and the Mac sends a `Budget`: what the ledger holds,
the cap, and which sessions the ledger holds already. The wake page keeps a journal of its own
wakes: it writes the start before it asks Scaleway, and works out the end from Scaleway's time
once the machine is off. It refuses when spent + storage since the Mac wrote + its sessions the
ledger does not hold yet + one full session would pass the cap. The Mac reads the journal over
SSH and bills those sessions (`miroir.jobs.demo.Demo.settle`).

Nothing here logs the password or the key: requests are logged by method, path and status.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol, cast
from urllib.error import HTTPError
from urllib.parse import parse_qs, quote
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

API_URL = "https://api.scaleway.com"
#: On the wake machine.
WAKE_ROOT = "/opt/miroir-wake"
WAKE_PORT = 8090
JOURNAL_FILE = "wakes.jsonl"
BUDGET_FILE = "budget.json"
TARGET_FILE = "target.json"
SECRETS_FILE = "secrets.json"

#: Scaleway still says "stopped" for a moment after it accepts a power on.
START_GRACE_S = 120.0
#: A session that never ran and ended within this long did not get a machine.
FAILED_BOOT_S = 600.0
#: How long the page keeps saying that no machine was free.
FAILURE_SHOWN_S = 600.0
#: The usual wait, for the waiting page's bar, and when it says that this is taking long.
USUAL_WAIT_S = 300.0
LONG_WAIT_S = 20 * 60.0
#: How often the page looks at the machine and the site.
LOOK_S = 30.0
LOOK_STARTING_S = 10.0
RELOAD_S = 10
API_TIMEOUT_S = 15.0
SITE_TIMEOUT_S = 5.0
STORE_TIMEOUT_S = 5.0
#: Password attempts a minute, per address and for all addresses together.
ATTEMPTS_PER_ADDRESS = 5
ATTEMPTS_ALL = 30
ATTEMPT_WINDOW_S = 60.0
MAX_BODY_BYTES = 2048
#: States in which the machine is on, or will be without help.
ON_STATES = ("running", "starting")


# --- what the Mac and the wake machine share -------------------------------------------------


@dataclass(frozen=True, slots=True)
class Session:
    """One power on from this page. Its start also names it."""

    start: float
    commercial_type: str
    before_stop: float | None = None
    """Scaleway's time of the stop before this start: where an earlier session ended."""
    end: float | None = None
    cancelled: bool = False
    """Scaleway never started the machine: nothing to bill."""


def sessions_from(lines: Iterable[str]) -> list[Session]:
    """The journal's sessions by start. A line a crash cut short is skipped: it was never
    fully on disk, so the power on it announced was never asked for."""
    found: dict[float, Session] = {}
    for line in lines:
        if not line.strip():
            continue
        try:
            event = cast("dict[str, object]", json.loads(line))
            if "start" in event:
                start = float(cast("float", event["start"]))
                stop = cast("float | None", event.get("before_stop"))
                kind = str(event["type"])
                found[start] = Session(start, kind, None if stop is None else float(stop))
            elif "end" in event:
                start = float(cast("float", event["of"]))
                found[start] = replace(found[start], end=float(cast("float", event["end"])))
            else:
                start = float(cast("float", event["cancelled"]))
                found[start] = replace(found[start], cancelled=True)
        except (ValueError, KeyError, TypeError, AttributeError):
            logger.warning("skipped a journal line that cannot be read (%d bytes)", len(line))
    return [found[start] for start in sorted(found)]


def session_eur(session: Session, now: float, eur_per_hour: float) -> float:
    """Its cost so far, rounded up to the minute as the ledger does."""
    end = now if session.end is None else session.end
    return max(1, math.ceil((end - session.start) / 60)) * eur_per_hour / 60


@dataclass(frozen=True, slots=True)
class Budget:
    """What the Mac knows, as of `sent_at`."""

    spent_eur: float
    """The ledger's total, plus anything running from the Mac at its longest."""
    cap_eur: float
    rest_eur_per_hour: float
    """Storage and the wake machine: billed whatever happens, so counted here since `sent_at`."""
    sent_at: float
    billed_through: float
    """Sessions that started at or before this time are in the ledger."""
    session_hours: float
    eur_per_hour: float

    def owed(self, sessions: Sequence[Session], now: float) -> float:
        rest = max(0.0, now - self.sent_at) / 3600 * self.rest_eur_per_hour
        new = sum(
            session_eur(s, now, self.eur_per_hour)
            for s in sessions
            if s.start > self.billed_through and not s.cancelled
        )
        return self.spent_eur + rest + new

    def may_wake(self, sessions: Sequence[Session], now: float) -> bool:
        worst = self.session_hours * self.eur_per_hour
        return self.owed(sessions, now) + worst <= self.cap_eur


def read_budget(path: Path) -> Budget | None:
    """None when the Mac sent nothing readable: the page then refuses to wake."""
    try:
        values = cast("dict[str, float]", json.loads(path.read_text(encoding="utf-8")))
        return Budget(**{key: float(value) for key, value in values.items()})
    except (OSError, ValueError, TypeError, AttributeError):
        logger.warning("no readable budget: refusing to wake")
        return None


@dataclass(frozen=True, slots=True)
class Target:
    """The demo machine, as `wake-install` left it."""

    server_id: str
    zone: str
    site_url: str
    commercial_type: str


# --- Scaleway ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Seen:
    state: str
    changed: float | None
    commercial_type: str


class RefusedError(Exception):
    """Scaleway said no."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(f"Scaleway {status} {kind}: {message}")
        text = f"{kind} {message}".lower()
        self.out_of_stock = (
            "out_of_stock" in text or "out of stock" in text or "no capacity" in text
        )


class NoAnswerError(Exception):
    """Scaleway did not answer: a request may or may not have gone through."""


class Machine(Protocol):
    def look(self) -> Seen: ...
    def power_on(self) -> None: ...


class Scaleway:
    """The demo machine through the Instance API. The key stays in one header."""

    def __init__(self, key: str, zone: str, server_id: str) -> None:
        self._key = key
        self._path = f"{API_URL}/instance/v1/zones/{zone}/servers/{server_id}"

    def _call(self, method: str, url: str, body: dict[str, str] | None = None) -> dict[str, object]:
        request = Request(  # noqa: S310 (a fixed https address)
            url,
            data=None if body is None else json.dumps(body).encode(),
            headers={"X-Auth-Token": self._key, "Content-Type": "application/json"},
            method=method,
        )
        try:
            with urlopen(request, timeout=API_TIMEOUT_S) as response:  # noqa: S310
                return cast("dict[str, object]", json.loads(response.read() or b"{}"))
        except HTTPError as err:
            try:
                found = cast("dict[str, object]", json.loads(err.read()))
            except (ValueError, OSError):
                found = {}
            kind, message = str(found.get("type", "unknown")), str(found.get("message", ""))
            raise RefusedError(err.code, kind, message) from None
        except (OSError, ValueError) as err:
            raise NoAnswerError(type(err).__name__) from None

    def look(self) -> Seen:
        server = cast("dict[str, object]", self._call("GET", self._path)["server"])
        changed = server.get("modification_date")
        return Seen(
            str(server.get("state")),
            None if changed is None else datetime.fromisoformat(str(changed)).timestamp(),
            str(server.get("commercial_type")),
        )

    def power_on(self) -> None:
        self._call("POST", f"{self._path}/action", {"action": "poweron"})


def site_answers(url: str) -> bool:
    """The page needs no session, so this never counts as a visit (the watcher's idle time)."""
    try:
        with urlopen(url, timeout=SITE_TIMEOUT_S) as response:  # noqa: S310 (our own https site)
            return response.status == 200
    except (OSError, ValueError):
        return False


# --- Object Storage ----------------------------------------------------------------------------


class StorageError(Exception):
    """The store did not answer, or refused: what it holds is unknown."""


class Store(Protocol):
    def read(self, name: str) -> bytes | None: ...
    def write(self, name: str, data: bytes) -> None: ...


class ObjectStore:
    """One bucket through the S3 API. A missing file reads as None; anything else that goes
    wrong raises, so a store that is down is never taken for an empty one. The secret key signs
    requests and is sent nowhere."""

    def __init__(
        self,
        access_key: str,
        secret_key: str,
        region: str,
        bucket: str,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._access_key = access_key
        self._secret_key = secret_key
        self._region = region
        self._host = f"{bucket}.s3.{region}.scw.cloud"
        self._clock = clock

    def _signed(self, method: str, path: str, data: bytes) -> dict[str, str]:
        """AWS Signature Version 4, with the three headers S3 needs."""
        stamp = datetime.fromtimestamp(self._clock(), UTC).strftime("%Y%m%dT%H%M%SZ")
        day = stamp[:8]
        digest = hashlib.sha256(data).hexdigest()
        names = "host;x-amz-content-sha256;x-amz-date"
        headers = f"host:{self._host}\nx-amz-content-sha256:{digest}\nx-amz-date:{stamp}\n"
        canonical = "\n".join((method, path, "", headers, names, digest))
        scope = f"{day}/{self._region}/s3/aws4_request"
        wanted = hashlib.sha256(canonical.encode()).hexdigest()
        to_sign = "\n".join(("AWS4-HMAC-SHA256", stamp, scope, wanted))
        key = f"AWS4{self._secret_key}".encode()
        for part in (day, self._region, "s3", "aws4_request"):
            key = hmac.new(key, part.encode(), hashlib.sha256).digest()
        signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
        return {
            "x-amz-content-sha256": digest,
            "x-amz-date": stamp,
            "Authorization": (
                f"AWS4-HMAC-SHA256 Credential={self._access_key}/{scope}, "
                f"SignedHeaders={names}, Signature={signature}"
            ),
        }

    def _call(self, method: str, name: str, data: bytes = b"") -> bytes:
        path = f"/{quote(name)}"
        request = Request(
            f"https://{self._host}{path}",
            data=data if method == "PUT" else None,
            headers=self._signed(method, path, data),
            method=method,
        )
        with urlopen(request, timeout=STORE_TIMEOUT_S) as response:  # noqa: S310
            return cast("bytes", response.read())

    def read(self, name: str) -> bytes | None:
        try:
            return self._call("GET", name)
        except HTTPError as err:
            if err.code == 404 and b"NoSuchKey" in err.read():
                return None
            raise StorageError(f"storage answered {err.code}") from None
        except (OSError, ValueError) as err:
            raise StorageError(type(err).__name__) from None

    def write(self, name: str, data: bytes) -> None:
        try:
            self._call("PUT", name, data)
        except HTTPError as err:
            raise StorageError(f"storage answered {err.code}") from None
        except (OSError, ValueError) as err:
            raise StorageError(type(err).__name__) from None


# --- what the page knows and does -------------------------------------------------------------


class Status(StrEnum):
    OFF = "off"
    READY = "ready"
    WAITING = "waiting"
    NO_STOCK = "no-stock"
    OVER_BUDGET = "over-budget"
    WRONG_TYPE = "wrong-type"
    BUSY = "busy"
    UNKNOWN = "unknown"


class Journal:
    """The wakes, as lines that only grow, each on disk before the call returns."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def sessions(self) -> list[Session]:
        try:
            return sessions_from(self.path.read_text(encoding="utf-8").splitlines())
        except FileNotFoundError:
            return []

    def add(self, event: dict[str, object]) -> None:
        data = json.dumps(event).encode() + b"\n"
        with self.path.open("ab+") as out:
            if out.seek(0, os.SEEK_END) > 0:
                out.seek(-1, os.SEEK_END)
                if out.read(1) != b"\n":  # a crash cut the last line short
                    data = b"\n" + data
            out.write(data)
            out.flush()
            os.fsync(out.fileno())


class Waker:
    """Decides what to show and powers on, one decision at a time, under one lock."""

    def __init__(
        self,
        folder: Path,
        machine: Machine,
        target: Target,
        *,
        probe: Callable[[str], bool] = site_answers,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.machine = machine
        self.target = target
        self.journal = Journal(folder / JOURNAL_FILE)
        self._budget_path = folder / BUDGET_FILE
        self._probe = probe
        self._clock = clock
        self._lock = threading.Lock()
        self._seen: Seen | None = None
        self._answers = False
        self._ran = False
        self._failed_at: float | None = None

    def _open(self) -> Session | None:
        for session in reversed(self.journal.sessions()):
            if session.end is None and not session.cancelled:
                return session
        return None

    def _update(self) -> None:
        """Look at the machine; close the open session when Scaleway says it ended."""
        try:
            seen = self.machine.look()
        except (NoAnswerError, RefusedError) as err:
            logger.warning("cannot see the machine: %s", err)
            self._seen = None
            self._answers = False
            return
        self._seen = seen
        if seen.state != "running":
            self._answers = False
        session = self._open()
        if session is None:
            return
        now = self._clock()
        if seen.state == "running":
            self._ran = True
        elif seen.state == "stopped" and now - session.start >= START_GRACE_S:
            self._close(session, seen.changed, now)

    def _close(self, session: Session, changed: float | None, now: float) -> None:
        if changed is None or changed <= session.start:
            self.journal.add({"cancelled": session.start})
            self._failed_at = now
        else:
            end = min(changed, now)
            self.journal.add({"end": end, "of": session.start})
            if not self._ran and end - session.start < FAILED_BOOT_S:
                self._failed_at = now
        self._ran = False

    def look(self) -> None:
        """One round of the background loop; the only thing that asks the site."""
        with self._lock:
            self._update()
            running = self._seen is not None and self._seen.state == "running"
        answers = running and self._probe(self.target.site_url)
        with self._lock:
            self._answers = answers

    def pause(self) -> float:
        """How long the background loop waits before the next look."""
        with self._lock:
            starting = self._open() is not None and not self._answers
        return LOOK_STARTING_S if starting else LOOK_S

    def _refusal(self, seen: Seen, now: float) -> Status | None:
        if seen.commercial_type != self.target.commercial_type:
            return Status.WRONG_TYPE
        budget = read_budget(self._budget_path)
        if budget is None or not budget.may_wake(self.journal.sessions(), now):
            return Status.OVER_BUDGET
        return None

    def _waking(self, seen: Seen) -> bool:
        """On, or powered on a moment ago and Scaleway still says "stopped"."""
        return seen.state in ON_STATES or (seen.state == "stopped" and self._open() is not None)

    def _on(self) -> Status:
        return Status.READY if self._answers else Status.WAITING

    def status(self) -> Status:
        """What to show, from the last look: an anonymous visit never calls Scaleway."""
        with self._lock:
            seen, now = self._seen, self._clock()
            if seen is None:
                return Status.UNKNOWN
            if self._waking(seen):
                return self._on()
            if self._failed_at is not None and now - self._failed_at < FAILURE_SHOWN_S:
                return Status.NO_STOCK
            if seen.state != "stopped":
                return Status.BUSY
            return self._refusal(seen, now) or Status.OFF

    def waiting_since(self) -> float | None:
        with self._lock:
            session = self._open()
        return None if session is None else session.start

    def wake(self) -> Status:
        """Power on, once. Call this only behind the password."""
        with self._lock:
            self._update()
            seen, now = self._seen, self._clock()
            if seen is None:
                return Status.UNKNOWN
            if self._waking(seen):
                return self._on()
            if seen.state != "stopped":
                return Status.BUSY
            refusal = self._refusal(seen, now)
            if refusal is not None:
                return refusal
            return self._power_on(seen, now)

    def _power_on(self, seen: Seen, now: float) -> Status:
        # The start is on disk first: a crash after the call leaves no session unbilled.
        self.journal.add({"start": now, "type": seen.commercial_type, "before_stop": seen.changed})
        self._failed_at = None
        self._ran = False
        try:
            self.machine.power_on()
        except NoAnswerError as err:
            logger.warning("no answer to the power on (%s): watching the machine", err)
        except RefusedError as err:
            self.journal.add({"cancelled": now})
            if err.out_of_stock:
                self._failed_at = now
                return Status.NO_STOCK
            logger.warning("power on refused: %s", err)
            return Status.UNKNOWN
        return Status.WAITING


class Attempts:
    """Password attempts in the last minute, per address and for all addresses together."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._by_address: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()

    def allow(self, address: str) -> bool:
        now = self._clock()
        with self._lock:
            for times in (self._all, *self._by_address.values()):
                while times and now - times[0] >= ATTEMPT_WINDOW_S:
                    times.popleft()
            self._by_address = {a: t for a, t in self._by_address.items() if t}
            times = self._by_address.setdefault(address, deque())
            if len(times) >= ATTEMPTS_PER_ADDRESS or len(self._all) >= ATTEMPTS_ALL:
                return False
            times.append(now)
            self._all.append(now)
            return True


# --- the pages --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Answer:
    status: int
    body: bytes = b""
    location: str | None = None


STYLE = """
:root{--blue:#000091;--ink:#161616;--soft:#666;--line:#ddd;--back:#fff;--error:#ce0500}
*{box-sizing:border-box}
body{margin:0;background:var(--back);color:var(--ink);line-height:1.5;
font-family:Marianne,Arial,Helvetica,sans-serif}
header{border-bottom:1px solid var(--line);padding:16px}
header strong{font-size:20px}
main{max-width:480px;margin:0 auto;padding:32px 16px}
h1{font-size:28px;line-height:1.25;margin:0 0 16px}
p{margin:0 0 16px}
label{display:block;font-weight:700;margin-bottom:8px}
input{width:100%;font-size:16px;padding:8px 16px;margin-bottom:16px;border:0;
border-bottom:2px solid #3a3a3a;background:#eee;border-radius:4px 4px 0 0}
button{font-size:16px;font-weight:500;padding:8px 24px;border:0;color:#fff;
background:var(--blue);cursor:pointer}
progress{width:100%;height:8px;accent-color:var(--blue);margin-bottom:16px}
.error{color:var(--error);font-weight:700}
.quiet{color:var(--soft);font-size:14px}
"""
FORM = """<form method="post" action="/">
<label for="password">Mot de passe</label>
<input id="password" name="password" type="password" required autofocus
 autocomplete="current-password">
<button type="submit">{button}</button>
</form>"""
ALLUMER = FORM.format(button="Allumer le site")
RETRY = FORM.format(button="Réessayer")


def page(title: str, body: str, *, status: int = 200, reload: str | None = None) -> Answer:
    refresh = (
        f'<meta http-equiv="refresh" content="{RELOAD_S};url={html.escape(reload, quote=True)}">'
        if reload
        else ""
    )
    text = (
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"{refresh}<title>{html.escape(title)}</title><style>{STYLE}</style></head>"
        f"<body><header><strong>Miroir</strong></header><main><h1>{html.escape(title)}</h1>"
        f"{body}</main></body></html>"
    )
    return Answer(status, text.encode())


def off_page(error: str = "", *, status: int = 200) -> Answer:
    note = f'<p class="error">{html.escape(error)}</p>' if error else ""
    text = (
        "<p>Le site de démonstration reste éteint entre deux visites. "
        "Entrez le mot de passe du site pour l’allumer : cela prend environ 5 minutes.</p>"
    )
    return page("Allumer Miroir", f"{text}{note}{ALLUMER}", status=status)


def waiting_page(since: float | None, now: float) -> Answer:
    bar = ""
    if since is not None:
        waited = max(0.0, now - since)
        minutes = int(waited // 60)
        bar = (
            f'<progress max="{USUAL_WAIT_S:.0f}" value="{min(waited, USUAL_WAIT_S):.0f}">'
            "</progress>"
            f'<p class="quiet">Attente : {minutes} min. Cette page se recharge seule.</p>'
        )
        if waited > LONG_WAIT_S:
            bar += "<p>C’est plus long que prévu. Vous pouvez prévenir le porteur du projet.</p>"
    text = "<p>La machine démarre, cela prend environ 5 minutes. Vous irez au site tout seul.</p>"
    return page("Le site s’allume", f"{text}{bar}", reload="/attente")


REFUSED_PAGES = {
    Status.NO_STOCK: (
        "Pas de machine disponible",
        "<p>Scaleway n’a pas de machine libre pour le moment. Le site n’a pas démarré. "
        f"Réessayez dans quelques minutes.</p>{RETRY}",
    ),
    Status.OVER_BUDGET: (
        "Budget atteint",
        "<p>Le budget de ce prototype est atteint : le site ne peut plus être allumé d’ici. "
        "Prévenez le porteur du projet.</p>",
    ),
    Status.WRONG_TYPE: (
        "Machine à remettre en place",
        "<p>La machine n’est pas dans sa configuration habituelle. "
        "Le porteur du projet doit la remettre en place.</p>",
    ),
    Status.BUSY: (
        "La machine s’éteint",
        "<p>La machine est en train de s’éteindre. Cette page se recharge seule, "
        "vous pourrez l’allumer dans une minute.</p>",
    ),
    Status.UNKNOWN: (
        "Service indisponible",
        "<p>Scaleway ne répond pas pour le moment. Réessayez dans quelques minutes.</p>",
    ),
}


class Pages:
    """The routes, as a plain function of a request."""

    def __init__(
        self,
        waker: Waker,
        password: str,
        *,
        clock: Callable[[], float] = time.time,
        attempts: Attempts | None = None,
    ) -> None:
        self.waker = waker
        self._password = password.encode()
        self._clock = clock
        self._attempts = attempts or Attempts(clock)

    def _shown(self, status: Status) -> Answer:
        if status is Status.READY:
            return Answer(302, location=self.waker.target.site_url)
        if status is Status.WAITING:
            return Answer(303, location="/attente")
        if status is Status.OFF:
            return off_page()
        title, body = REFUSED_PAGES[status]
        return page(title, body, reload="/" if status is Status.BUSY else None)

    def respond(self, method: str, path: str, address: str, body: bytes) -> Answer:
        route = (method, path)
        if route == ("POST", "/"):
            return self._try_password(address, body)
        if route == ("GET", "/"):
            return self._shown(self.waker.status())
        if route == ("GET", "/attente"):
            return self._waiting()
        if route == ("GET", "/sante"):
            return Answer(200, b"ok")
        return page("Page introuvable", "<p>Cette adresse n’existe pas.</p>", status=404)

    def _waiting(self) -> Answer:
        status = self.waker.status()
        if status is Status.WAITING:
            return waiting_page(self.waker.waiting_since(), self._clock())
        return self._shown(status) if status is Status.READY else Answer(303, location="/")

    def _try_password(self, address: str, body: bytes) -> Answer:
        if not self._attempts.allow(address):
            return off_page("Trop d’essais. Réessayez dans une minute.", status=429)
        given = parse_qs(body.decode("utf-8", "replace")).get("password", [""])[0]
        if not hmac.compare_digest(given.strip().encode(), self._password):
            return off_page("Mot de passe incorrect.", status=403)
        status = self.waker.wake()
        return Answer(303, location="/attente") if status is Status.READY else self._shown(status)


class Handler(BaseHTTPRequestHandler):
    """HTTP on the loopback, behind Caddy, which sets `X-Forwarded-For` to the visitor."""

    pages: Pages
    server_version = "miroir"
    sys_version = ""
    timeout = 15

    def do_GET(self) -> None:
        self._answer(b"")

    def do_POST(self) -> None:
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = -1
        if not 0 <= size <= MAX_BODY_BYTES:
            self.send_error(413)
            return
        self._answer(self.rfile.read(size))

    def _answer(self, body: bytes) -> None:
        forwarded = self.headers.get("X-Forwarded-For", "").split(",")[-1].strip()
        path = self.path.split("?")[0]
        answer = self.pages.respond(self.command, path, forwarded or self.client_address[0], body)
        self.send_response(answer.status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(answer.body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
            "base-uri 'none'; frame-ancestors 'none'",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        if answer.location is not None:
            self.send_header("Location", answer.location)
        self.end_headers()
        self.wfile.write(answer.body)
        logger.info("%s %s %d", self.command, path, answer.status)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """`_answer` logs the request, without its query or anything it carries."""

    def log_message(self, format: str, *args: object) -> None:
        """The base class would log the raw request line."""


def _look_forever(waker: Waker) -> None:
    while True:
        try:
            waker.look()
        except Exception:
            logger.exception("look failed")
        time.sleep(waker.pause())


def serve(folder: str = WAKE_ROOT, port: int = WAKE_PORT) -> None:
    """Run the page until the process ends (the systemd unit, `miroir.jobs.wake`)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = Path(folder)
    secrets = cast("dict[str, str]", json.loads((root / SECRETS_FILE).read_text(encoding="utf-8")))
    target = Target(**json.loads((root / TARGET_FILE).read_text(encoding="utf-8")))
    machine = Scaleway(secrets["scw_secret_key"], target.zone, target.server_id)
    waker = Waker(root / "state", machine, target)
    waker.look()
    threading.Thread(target=_look_forever, args=(waker,), daemon=True).start()

    class Bound(Handler):
        pages = Pages(waker, secrets["password"])

    ThreadingHTTPServer(("127.0.0.1", port), Bound).serve_forever()
