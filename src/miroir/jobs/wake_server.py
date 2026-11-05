"""The wake page: a Scaleway Serverless Function that powers the demo machine on for a visitor.

This one file is the function's whole code (`miroir.jobs.wake` zips and deploys it): `handle` is
its entry point, it uses the standard library only and imports nothing of `miroir`. The Mac
imports it too, for `Session`, `Budget` and the store, and tests drive it directly.

Nothing runs between visits, so the page keeps nothing itself. Each request looks at the machine
(and at the site when the machine runs), and what must last is in Object Storage: the journal of
wakes, which only the page writes, and the budget, which only the Mac writes. `max_scale: 1` and
one request at a time per instance serialise every request: that is what makes the journal's read
then write safe, and two wakes one power on. An instance vanishes after 15 idle minutes at most,
and the password limiter, in memory, goes with it.

A visitor opens the page and gives the site's shared password. The password is compared in
constant time and attempts are rate limited; nothing else powers anything on. The page then
powers the demo machine on, as an L4 only, and leaves a signed cookie that remembers the password
for an hour. The waiting page polls `/etat` until the site answers, each poll being the page's
next look, then sends the visitor there with a pass of one minute, signed with a key made from
the password. The site, which holds the password too, opens a session from it (`PASS_PATH`). So a
visitor gives the password once. Without the cookie nobody gets a pass, and the site asks for it.

Money. The Mac's ledger stays the record and the Mac sends a `Budget`: what the ledger holds,
the cap, and which sessions the ledger holds already. The page writes the start of a wake to the
journal before it asks Scaleway; no write, no power on. It works out the end from Scaleway's
time, at the first request after the machine is off. It refuses when spent + storage since the
Mac wrote + its sessions the ledger does not hold yet + one full session would pass the cap, and
when the store cannot be read. The Mac reads the journal and bills those sessions, from
Scaleway's stop time when nobody came back to the page (`miroir.jobs.demo.Demo.settle`).

Nothing here logs the password or the keys: requests are logged by method, path and status.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import logging
import math
import os
import random
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Protocol, cast
from urllib.error import HTTPError
from urllib.parse import parse_qs, quote
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

API_URL = "https://api.scaleway.com"
#: In the store.
JOURNAL_FILE = "wakes.jsonl"
BUDGET_FILE = "budget.json"

#: Scaleway still says "stopped" for a moment after it accepts a power on.
START_GRACE_S = 120.0
#: A session that ended within this long did not get a machine. It may have had one, for a few
#: minutes, stopped by hand: nothing remembers, and the worst outcome is a wrong message.
FAILED_BOOT_S = 600.0
#: How long the page keeps saying that no machine was free.
FAILURE_SHOWN_S = 600.0
#: The usual wait, for the waiting page's bar, and when it says that this is taking long.
USUAL_WAIT_S = 300.0
LONG_WAIT_S = 20 * 60.0
RELOAD_S = 10
#: Short: a function gets 30 s for a request, and a power on makes five calls at most.
API_TIMEOUT_S = 6.0
SITE_TIMEOUT_S = 3.0
STORE_TIMEOUT_S = 5.0
#: Password attempts a minute, per address and for all addresses together.
ATTEMPTS_PER_ADDRESS = 5
ATTEMPTS_ALL = 30
ATTEMPT_WINDOW_S = 60.0
MAX_BODY_BYTES = 2048
#: The site's page for a pass (`miroir.web.app`), how long a pass lasts, and how long the page
#: remembers the password: as long as a wait may take. Different labels make different keys.
PASS_PATH = "/entree"  # noqa: S105 (an address)
PASS_SECONDS = 60.0
COOKIE_SECONDS = 3600.0
PASS_LABEL = "wake-pass"  # noqa: S105 (a label, not a secret)
COOKIE_LABEL = "wake-cookie"
MAX_EXPIRY_DIGITS = 12
COOKIE = "miroir_reveil"
#: The works the waiting page shows: their notes, and their images in a folder beside this file.
#: How they were chosen and how to change them: docs/prototype.md, "Waiting page".
ART_FILE = "wake_art.json"
ART_FOLDER = "oeuvres"
ART_CACHE = "public, max-age=31536000, immutable"
#: States in which the machine is on, or will be without help.
ON_STATES = ("running", "starting")


# --- what the Mac and the page share ------------------------------------------------------------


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
    failed: float | None = None
    """When a cancelled session showed that no machine came, for the page to say so."""


def sessions_from(lines: Iterable[str]) -> list[Session]:
    """The journal's sessions by start. A line that cannot be read is skipped."""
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
                failed = cast("float | None", event.get("failed"))
                found[start] = replace(
                    found[start], cancelled=True, failed=None if failed is None else float(failed)
                )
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
    """Storage: billed whatever happens, so counted here since `sent_at`."""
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


def read_budget(store: Store) -> Budget | None:
    """None when the Mac sent nothing readable: the page then refuses to wake. A store that
    does not answer raises `StorageError`."""
    try:
        data = store.read(BUDGET_FILE)
        values = cast("dict[str, float]", json.loads(data or b""))
        return Budget(**{key: float(value) for key, value in values.items()})
    except (ValueError, TypeError, AttributeError):
        logger.warning("no readable budget: refusing to wake")
        return None


@dataclass(frozen=True, slots=True)
class Target:
    """The demo machine, as `miroir demo wake` left it."""

    server_id: str
    zone: str
    site_url: str
    commercial_type: str


# --- the pass from the page to the site ---------------------------------------------------------


def _signature(password: str, label: str, expires: str) -> str:
    key = hmac.new(password.encode(), label.encode(), hashlib.sha256).digest()
    return hmac.new(key, expires.encode(), hashlib.sha256).hexdigest()


def _signed(password: str, label: str, expires: float) -> str:
    text = str(int(expires))
    return f"{text}.{_signature(password, label, text)}"


def _good(token: str | None, password: str, label: str, now: float) -> bool:
    expires, _, given = (token or "").partition(".")
    if not (expires.isascii() and expires.isdigit() and len(expires) <= MAX_EXPIRY_DIGITS):
        return False
    expected = _signature(password, label, expires)
    return hmac.compare_digest(given.encode(), expected.encode()) and int(expires) >= now


def make_pass(password: str, expires: float) -> str:
    """What the page gives the site: both hold the password, so no other secret is needed."""
    return _signed(password, PASS_LABEL, expires)


def pass_ok(token: str | None, password: str, now: float) -> bool:
    return _good(token, password, PASS_LABEL, now)


def make_cookie(password: str, expires: float) -> str:
    """What the page gives a visitor who gave the password: their proof until the site is up."""
    return _signed(password, COOKIE_LABEL, expires)


def cookie_ok(token: str | None, password: str, now: float) -> bool:
    return _good(token, password, COOKIE_LABEL, now)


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
    """The machine is starting."""
    LOADING = "loading"
    """The machine runs and the site does not answer yet."""
    NO_STOCK = "no-stock"
    OVER_BUDGET = "over-budget"
    WRONG_TYPE = "wrong-type"
    BUSY = "busy"
    UNKNOWN = "unknown"


#: What the waiting page calls each state it waits through, and the states it waits through.
STAGES = {Status.WAITING: "machine", Status.LOADING: "site", Status.READY: "ready"}
WAITS = (Status.WAITING, Status.LOADING)


class Journal:
    """The wakes, as lines in one stored file. An addition reads the file and writes it back:
    safe because requests come one at a time and only the page writes here."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def _text(self) -> str:
        return (self._store.read(JOURNAL_FILE) or b"").decode("utf-8", "replace")

    def sessions(self) -> list[Session]:
        return sessions_from(self._text().splitlines())

    def add(self, event: dict[str, object]) -> None:
        text = self._text()
        if text and not text.endswith("\n"):
            text += "\n"
        self._store.write(JOURNAL_FILE, f"{text}{json.dumps(event)}\n".encode())


def open_session(sessions: Sequence[Session]) -> Session | None:
    for session in reversed(sessions):
        if session.end is None and not session.cancelled:
            return session
    return None


def failed_lately(sessions: Sequence[Session], now: float) -> bool:
    """The last wake got no machine, a short while ago. A long time later it is old news."""
    if not sessions:
        return False
    last = sessions[-1]
    when = last.failed
    if last.end is not None and last.end - last.start < FAILED_BOOT_S:
        when = last.end
    return when is not None and now - when < FAILURE_SHOWN_S


class Waker:
    """Decides what to show and powers on. It holds nothing between two requests: each one
    asks Scaleway and the store, so a new instance sees what the last one saw."""

    def __init__(
        self,
        store: Store,
        machine: Machine,
        target: Target,
        *,
        probe: Callable[[str], bool] = site_answers,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.machine = machine
        self.target = target
        self.journal = Journal(store)
        self._store = store
        self._probe = probe
        self._clock = clock

    def _look(self) -> Seen | None:
        try:
            return self.machine.look()
        except (NoAnswerError, RefusedError) as err:
            logger.warning("cannot see the machine: %s", err)
            return None

    def _sessions(self, seen: Seen, now: float) -> list[Session]:
        """The journal, once the open session is closed if Scaleway says it ended."""
        sessions = self.journal.sessions()
        session = open_session(sessions)
        if session is None or seen.state != "stopped" or now - session.start < START_GRACE_S:
            return sessions
        changed = seen.changed
        if changed is None or changed <= session.start:
            # Nothing moved. It failed at the end of the grace, even if seen days later.
            failed = session.start + START_GRACE_S
            self.journal.add({"cancelled": session.start, "failed": failed})
        else:
            self.journal.add({"end": min(changed, now), "of": session.start})
        return self.journal.sessions()

    def _on(self, seen: Seen) -> Status:
        if seen.state != "running":
            return Status.WAITING
        return Status.READY if self._probe(self.target.site_url) else Status.LOADING

    def _waking(self, seen: Seen, sessions: Sequence[Session]) -> bool:
        """On, or powered on a moment ago and Scaleway still says "stopped"."""
        return seen.state in ON_STATES or (
            seen.state == "stopped" and open_session(sessions) is not None
        )

    def _refusal(self, seen: Seen, sessions: Sequence[Session], now: float) -> Status | None:
        if seen.commercial_type != self.target.commercial_type:
            return Status.WRONG_TYPE
        budget = read_budget(self._store)
        if budget is None or not budget.may_wake(sessions, now):
            return Status.OVER_BUDGET
        return None

    def _without_store(self, seen: Seen, err: StorageError) -> Status:
        """A site that runs can still be reached; nothing else can be decided."""
        logger.warning("no answer from the store: %s", err)
        return self._on(seen) if seen.state in ON_STATES else Status.UNKNOWN

    def status(self) -> Status:
        """What to show. Every visit asks Scaleway, with or without the password."""
        seen = self._look()
        if seen is None:
            return Status.UNKNOWN
        now = self._clock()
        try:
            sessions = self._sessions(seen, now)
            if self._waking(seen, sessions):
                return self._on(seen)
            if failed_lately(sessions, now):
                return Status.NO_STOCK
            if seen.state != "stopped":
                return Status.BUSY
            return self._refusal(seen, sessions, now) or Status.OFF
        except StorageError as err:
            return self._without_store(seen, err)

    def waiting_since(self) -> float | None:
        try:
            session = open_session(self.journal.sessions())
        except StorageError:
            return None
        return None if session is None else session.start

    def wake(self) -> Status:
        """Power on, once. Call this only behind the password."""
        seen = self._look()
        if seen is None:
            return Status.UNKNOWN
        now = self._clock()
        try:
            sessions = self._sessions(seen, now)
            if self._waking(seen, sessions):
                return Status.WAITING
            if seen.state != "stopped":
                return Status.BUSY
            refusal = self._refusal(seen, sessions, now)
            if refusal is not None:
                return refusal
            # The start is stored first: a crash after the call leaves no session unbilled.
            self.journal.add(
                {"start": now, "type": seen.commercial_type, "before_stop": seen.changed}
            )
        except StorageError as err:
            return self._without_store(seen, err)
        return self._power_on(now)

    def _power_on(self, now: float) -> Status:
        try:
            self.machine.power_on()
        except NoAnswerError as err:
            logger.warning("no answer to the power on (%s): watching the machine", err)
        except RefusedError as err:
            return self._refused(err, now)
        return Status.WAITING

    def _refused(self, err: RefusedError, now: float) -> Status:
        event: dict[str, object] = {"cancelled": now}
        if err.out_of_stock:
            event["failed"] = now
        else:
            logger.warning("power on refused: %s", err)
        try:
            self.journal.add(event)
        except StorageError as lost:
            # Still open in the journal: the next request closes it, as a wake that never moved.
            logger.warning("no answer from the store: %s", lost)
        return Status.NO_STOCK if err.out_of_stock else Status.UNKNOWN


class Attempts:
    """Password attempts in the last minute, per address and for all addresses together. In
    memory: a new instance starts afresh, which takes an attacker at least 15 idle minutes."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._by_address: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()

    def allow(self, address: str) -> bool:
        now = self._clock()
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
    cookie: str | None = None
    content_type: str = "text/html; charset=utf-8"
    script: bool = False
    """It runs `SCRIPT`, the one script any page may run, may ask for `/etat`, shows `/oeuvres`."""
    cache: str = "no-store"
    binary: bool = False


#: Blue France, red Marianne and gold in the glass, the site's blue and greys around it. Nothing
#: to load: the first visit after a quiet spell already waits for the function to start.
STYLE = """
:root{color-scheme:light dark;--blue:#000091;--press:#1212ff;--ink:#161616;--soft:#595959;
--line:#ddd;--back:#fff;--tint:#f5f5fe;--field:#eee;--bar:#3a3a3a;--error:#b60000;--lead:#2b2b4d;
--dim:#e3e3fd;--mur:#f3f1ec;--ease:cubic-bezier(.23,1,.32,1)}
@media (prefers-color-scheme:dark){:root{--blue:#8585f6;--press:#b1b1f9;--ink:#eee;--soft:#b5b5b5;
--line:#353535;--back:#161616;--tint:#1b1b35;--field:#2a2a2a;--bar:#cecece;--error:#ff9c8f;
--lead:#0b0b1f;--dim:#23234a;--mur:#1f1f1f}button{color:#161616}}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--back);color:var(--ink);line-height:1.5;
font-family:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;
-webkit-text-size-adjust:100%}
header{display:flex;align-items:center;gap:12px;border-bottom:1px solid var(--line);
padding:12px 16px}
header svg{width:32px;height:32px;flex:none}
header strong{display:block;font-size:20px;line-height:1.2}
header span{display:block;color:var(--soft);font-size:14px;line-height:1.3}
main{max-width:480px;margin:0 auto;padding:32px 16px 48px;animation:rise .28s var(--ease) both}
h1{font-size:28px;line-height:1.25;margin:0 0 16px;letter-spacing:-.01em}
p{margin:0 0 16px}
label{display:block;font-weight:700;margin-bottom:8px}
input{width:100%;font:inherit;color:inherit;padding:10px 16px;margin-bottom:16px;border:0;
border-bottom:2px solid var(--bar);background:var(--field);border-radius:4px 4px 0 0}
button,.bouton{display:inline-block;font:inherit;font-weight:500;padding:10px 24px;border:0;
color:#fff;background:var(--blue);cursor:pointer;text-decoration:none;
transition:transform .16s ease-out}
button:active,.bouton:active{transform:scale(.97)}
@media (hover:hover) and (pointer:fine){button:hover,.bouton:hover{background:var(--press)}}
:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
.error{color:var(--error);font-weight:700}
.quiet{color:var(--soft);font-size:14px}
@keyframes rise{from{opacity:0;transform:translateY(6px)}}
main.salle{max-width:1040px;display:grid;gap:24px}
.suivi{align-self:center}
.titre{display:flex;align-items:center;gap:12px;margin-bottom:12px}
.titre h1{margin:0}
.rose{flex:none;width:48px;height:48px;color:var(--lead)}
.rose svg{display:block;width:100%;height:100%;overflow:visible}
.plomb{fill:var(--dim);stroke:currentColor;stroke-width:3}
.verre use{opacity:.1;animation:vitrail 7.2s linear infinite}
.coeur{animation:coeur 3.6s ease-in-out infinite}
.anneau{opacity:.45;transition:opacity 1.2s ease-out}
[data-stage=site] .anneau,[data-stage=ready] .anneau{opacity:1}
[data-stage=ready] .verre use{animation:none;opacity:1}
@keyframes vitrail{0%,100%{opacity:.1}8%{opacity:1}46%{opacity:.1}}
@keyframes coeur{0%,100%{opacity:.45}50%{opacity:1}}
.annonce{font-size:18px;font-weight:500;margin-bottom:12px}
.etapes{list-style:none;margin:0 0 12px;padding:0;font-size:14px;color:var(--soft)}
.etapes li{display:flex;align-items:center;gap:8px;padding:2px 0}
.etapes li::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--line);
transition:transform .2s var(--ease)}
.etapes [aria-current]{color:var(--ink);font-weight:500}
.etapes [aria-current]::before{background:var(--blue);transform:scale(1.25)}
[data-stage=site] [data-etape=machine]::before,[data-stage=ready] [data-etape]::before{
background:var(--blue)}
.promesse{border-top:1px solid var(--line);padding-top:12px;margin:16px 0 0;color:var(--soft);
font-size:14px}
figure{margin:0}
.cadre{position:relative;aspect-ratio:1;max-height:62vh;width:100%;background:var(--mur);
overflow:hidden}
.cadre img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;opacity:0;
transition:opacity 1.4s ease-in-out}
.cadre img.vue{opacity:1}
figcaption{min-height:92px;padding-top:12px;transition:opacity .3s ease-out}
figcaption.passe{opacity:0}
figcaption a{display:block;color:var(--ink);font-weight:700;text-underline-offset:3px}
figcaption span{display:block;font-size:14px;color:var(--soft)}
.ligne{display:flex;justify-content:flex-end}
.discret{background:none;color:var(--blue)!important;padding:6px 8px;font-size:14px}
@media (hover:hover) and (pointer:fine){.discret:hover{background:var(--tint)}}
@media (min-width:860px){main.salle{grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);
gap:40px;align-items:start}}
@media (max-width:859px){.suivi{order:-1}.promesse{display:none}
main.salle{gap:16px;padding-top:16px}
.etapes{display:flex;flex-wrap:wrap;gap:0 12px;font-size:13px}figcaption{min-height:126px}
h1{font-size:24px}}
@media (max-width:480px){header span{display:none}}
@media (prefers-reduced-motion:reduce){
main{animation:none}
.verre use{animation:none;opacity:.8}
.coeur{animation:none;opacity:.9}
button,.bouton{transition:none}
.cadre img,figcaption{transition:none}
}
"""


#: A small rose window beside the title. One pane, pointing up, in a window centred on (0, 0).
PANE = '<defs><path id="a" d="M-11-44-23-80A24 24 0 0 1 23-80L11-44Z"/></defs>'
GLASS = ("#2f4bdc", "#e1000f", "#f2b632", "#2f4bdc", "#e1000f", "#17a673")


def rose() -> str:
    """Each pane lights in turn, around the ring: a CSS animation of opacity only, so it goes
    on while a poll fails or the page waits for the function."""
    turns = [f'<use href="#a" transform="rotate({n * 30})"' for n in range(12)]
    lead = "".join(f"{use}/>" for use in turns)
    glass = "".join(
        f'{use} fill="{GLASS[n % 6]}" style="animation-delay:{(n - 12) * 0.6:.1f}s"/>'
        for n, use in enumerate(turns)
    )
    return (
        '<svg viewBox="-104 -104 208 208" aria-hidden="true" focusable="false">'
        f'{PANE}<g class="plomb">{lead}<circle r="30"/></g>'
        f'<g class="verre"><g class="anneau">{glass}</g></g>'
        '<circle class="coeur" r="30" fill="#f2b632"/></svg>'
    )


MARK = (
    '<svg viewBox="-104 -104 208 208" aria-hidden="true" focusable="false">'
    '<circle r="100" fill="#000091"/><circle r="62" fill="none" stroke="#fff" stroke-width="10"/>'
    '<circle r="22" fill="#fff"/></svg>'
)

BUTTON_FORM = '<form method="post" action="/allumer"><button type="submit">{button}</button></form>'
FORM = """<form method="post" action="/">
<label for="password">Mot de passe</label>
<input id="password" name="password" type="password" required autofocus
 autocomplete="current-password">
<button type="submit">{button}</button>
</form>"""
#: Polls `/etat` and changes the work. It never gives up on either, and never moves the rose:
#: CSS does. A failed poll says so and tries again; a failed image goes to the next one. The
#: next image loads only when its turn comes, and each work shows once before any shows again.
SCRIPT = """(function () {
  var main = document.getElementById("attente");
  var said = document.getElementById("annonce");
  var time = document.getElementById("duree");
  var trouble = document.getElementById("souci");
  var late = document.getElementById("tard");
  var since = main.dataset.waited ? Date.now() - main.dataset.waited * 1000 : null;
  var fails = 0;
  function tick() {
    if (since === null) return;
    var seconds = (Date.now() - since) / 1000;
    time.textContent = "Attente : " + Math.floor(seconds / 60) + " min.";
    late.hidden = seconds <= Number(late.dataset.after);
  }
  function show(stage) {
    if (main.dataset.stage === stage) return;
    main.dataset.stage = stage;
    document.querySelectorAll("[data-etape]").forEach(function (step) {
      if (step.dataset.etape === stage) {
        step.setAttribute("aria-current", "step");
        said.textContent = step.textContent + ".";
      } else {
        step.removeAttribute("aria-current");
      }
    });
  }
  function next() {
    setTimeout(poll, 4000);
  }
  function failed() {
    fails += 1;
    if (fails > 1) trouble.textContent = "La connexion hésite, nouvel essai en cours.";
    next();
  }
  function poll() {
    var stop = new AbortController();
    var limit = setTimeout(function () { stop.abort(); }, 25000);
    fetch("/etat", { signal: stop.signal })
      .then(function (reply) {
        clearTimeout(limit);
        if (!reply.ok) throw new Error();
        return reply.json();
      })
      .then(function (state) {
        if (state.stage === "unknown") return failed();
        fails = 0;
        trouble.textContent = "";
        if (state.stage === "other") return location.replace("/");
        show(state.stage);
        if (state.stage === "ready") {
          return setTimeout(function () { location.replace("/entrer"); }, 700);
        }
        if (typeof state.waited === "number") since = Date.now() - state.waited * 1000;
        tick();
        next();
      })
      .catch(function () {
        clearTimeout(limit);
        failed();
      });
  }
  setInterval(tick, 15000);
  poll();

  var data = document.getElementById("oeuvres");
  if (!data) return;
  var works = JSON.parse(data.textContent);
  var figure = document.getElementById("vue");
  var caption = figure.querySelector("figcaption");
  var link = document.getElementById("titre");
  var detail = document.getElementById("detail");
  var credit = document.getElementById("credit");
  var layers = figure.querySelectorAll("img");
  var shown = works[Number(data.dataset.first)];
  var still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  var pause = still ? 20000 : 9000;
  var order = [], timer = 0, missed = 0, moving = false;
  function deal() {
    order = works.filter(function (work) { return work !== shown; });
    for (var n = order.length - 1; n > 0; n -= 1) {
      var other = Math.floor(Math.random() * (n + 1));
      var kept = order[n];
      order[n] = order[other];
      order[other] = kept;
    }
  }
  function words(work) {
    link.textContent = work.title;
    link.href = work.url;
    detail.textContent = [work.by, work.place, work.date].filter(Boolean).join(" · ");
    credit.textContent = work.credit;
    caption.classList.remove("passe");
  }
  function swap(work, source) {
    var front = layers[0].classList.contains("vue") ? layers[0] : layers[1];
    var back = front === layers[0] ? layers[1] : layers[0];
    function done() {
      back.alt = work.alt;
      back.classList.add("vue");
      front.classList.remove("vue");
      front.alt = "";
      caption.classList.add("passe");
      setTimeout(function () { words(work); }, still ? 0 : 300);
      shown = work;
      missed = 0;
      moving = false;
      timer = setTimeout(due, pause);
    }
    back.src = source;
    back.decode().then(done, done);
  }
  function advance() {
    if (moving) return;
    moving = true;
    clearTimeout(timer);
    if (!order.length) deal();
    var work = order.shift();
    var image = new Image();
    image.onload = function () { swap(work, image.src); };
    image.onerror = function () {
      moving = false;
      missed += 1;
      if (missed < works.length) advance();
      else figure.hidden = true;
    };
    image.src = "/oeuvres/" + work.image + ".jpg";
  }
  function due() {
    if (document.hidden || figure.matches(":hover") || figure.contains(document.activeElement)) {
      timer = setTimeout(due, 2000);
    } else {
      advance();
    }
  }
  var button = document.getElementById("suivante");
  button.hidden = false;
  button.addEventListener("click", advance);
  if (layers[0].complete && !layers[0].naturalWidth) advance();
  else layers[0].addEventListener("error", advance);
  timer = setTimeout(due, pause);
})();"""
SCRIPT_HASH = base64.b64encode(hashlib.sha256(SCRIPT.encode()).digest()).decode()
#: One step for a page: nothing shows while the browser goes there.
STILL = {"machine": "La machine démarre", "site": "Le site se charge", "ready": "C’est prêt"}


def page(
    title: str,
    body: str,
    *,
    status: int = 200,
    head: str = "",
    script: bool = False,
    main: str = "",
) -> Answer:
    """A page. With `main`, the attributes of its `<main>`, the body holds its own title."""
    content = body if main else f"<h1>{html.escape(title)}</h1>{body}"
    text = (
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="theme-color" content="#000091">'
        f"{head}<title>{html.escape(title)} · Miroir</title><style>{STYLE}</style></head>"
        f"<body><header>{MARK}<div><strong>Miroir</strong>"
        "<span>Retrouver une œuvre ou un monument à partir d’une photo</span></div></header>"
        f"<main {main}>{content}</main>"
        f"{f'<script>{SCRIPT}</script>' if script else ''}</body></html>"
    )
    return Answer(status, text.encode(), script=script)


def _refresh(url: str, seconds: int) -> str:
    return f'<meta http-equiv="refresh" content="{seconds};url={html.escape(url, quote=True)}">'


def _start(*, trusted: bool, button: str) -> str:
    """The form that starts the site: a visitor who gave the password just now only clicks."""
    return (BUTTON_FORM if trusted else FORM).format(button=button)


def off_page(error: str = "", *, status: int = 200, trusted: bool = False) -> Answer:
    note = f'<p class="error" role="alert">{html.escape(error)}</p>' if error else ""
    ask = "Allumez-le" if trusted else "Entrez le mot de passe pour l’allumer"
    text = (
        "<p>Le site de démonstration reste éteint entre deux visites. "
        f"{ask} : cela prend environ 5 minutes.</p>"
    )
    start = _start(trusted=trusted, button="Allumer le site")
    return page("Allumer Miroir", f"{text}{note}{start}", status=status)


def _gallery(art: Sequence[Mapping[str, str]], first: int) -> str:
    """The heart of the wait. Its data is a data block, which the policy need not allow."""
    work = art[first]
    data = json.dumps(list(art), ensure_ascii=False).replace("<", "\\u003c")
    detail = " · ".join(part for part in (work["by"], work["place"], work["date"]) if part)
    return (
        '<figure id="vue"><div class="cadre">'
        f'<img class="vue" src="/oeuvres/{html.escape(work["image"], quote=True)}.jpg" '
        f'alt="{html.escape(work["alt"], quote=True)}" fetchpriority="high"><img alt="">'
        "</div><figcaption>"
        f'<a id="titre" href="{html.escape(work["url"], quote=True)}" target="_blank" '
        f'rel="noopener noreferrer">{html.escape(work["title"])}</a>'
        f'<span id="detail">{html.escape(detail)}</span>'
        f'<span id="credit">{html.escape(work["credit"])}</span>'
        "</figcaption></figure>"
        '<div class="ligne"><button class="discret" id="suivante" type="button" hidden>'
        "Œuvre suivante</button></div>"
        f'<script type="application/json" id="oeuvres" data-first="{first}">{data}</script>'
    )


def waiting_page(
    stage: str,
    since: float | None,
    now: float,
    art: Sequence[Mapping[str, str]] = (),
    first: int = 0,
) -> Answer:
    waited = None if since is None else int(max(0.0, now - since))
    steps = "".join(
        f'<li data-etape="{name}"{" aria-current=step" if name == stage else ""}>{label}</li>'
        for name, label in STILL.items()
    )
    duree = "" if waited is None else f"Attente : {waited // 60} min."
    suivi = (
        f'<section class="suivi"><div class="titre"><div class="rose">{rose()}</div>'
        "<h1>Le site s’allume</h1></div>"
        f'<p class="annonce" id="annonce" role="status" aria-live="polite">{STILL[stage]}.</p>'
        f'<ol class="etapes">{steps}</ol>'
        f'<p class="quiet"><span id="duree">{duree}</span> '
        "D’habitude, environ 5 minutes. Vous irez au site tout seul.</p>"
        '<p class="quiet" id="souci" role="status"></p>'
        f'<p class="quiet" id="tard" data-after="{LONG_WAIT_S:.0f}"'
        f"{'' if waited is not None and waited > LONG_WAIT_S else ' hidden'}>"
        "C’est plus long que prévu. Vous pouvez prévenir le porteur du projet.</p>"
        '<p class="promesse">En attendant, quelques œuvres parmi plus de 2 millions d’images '
        "du patrimoine français. Les liens s’ouvrent dans un nouvel onglet.</p></section>"
    )
    gallery = f"<section>{_gallery(art, first)}</section>" if art else ""
    head = (
        _refresh("/entrer", 0)
        if stage == "ready"
        else f"<noscript>{_refresh('/attente', RELOAD_S)}</noscript>"
    )
    attributes = (
        f'class="salle" id="attente" data-stage="{stage}" data-waited="{waited or ""}"'
        if art
        else f'id="attente" data-stage="{stage}" data-waited="{waited or ""}"'
    )
    return page("Le site s’allume", f"{gallery}{suivi}", head=head, script=True, main=attributes)


REFUSED_PAGES = {
    Status.OVER_BUDGET: (
        "Budget atteint",
        "<p>Le budget de ce prototype est atteint : le site ne peut plus être allumé d’ici.</p>"
        "<p>Prévenez le porteur du projet.</p>",
    ),
    Status.WRONG_TYPE: (
        "Machine à remettre en place",
        "<p>La machine n’est pas dans sa configuration habituelle.</p>"
        "<p>Prévenez le porteur du projet : il doit la remettre en place.</p>",
    ),
    Status.BUSY: (
        "La machine s’éteint",
        "<p>La machine est en train de s’éteindre. Cette page se recharge seule : "
        "vous pourrez l’allumer dans une minute.</p>",
    ),
    Status.UNKNOWN: (
        "Service indisponible",
        "<p>Scaleway ne répond pas pour le moment.</p>"
        '<p><a class="bouton" href="/">Réessayer</a></p>',
    ),
}


def no_stock_page(*, trusted: bool) -> Answer:
    text = (
        "<p>Scaleway n’a pas de machine libre pour le moment. Le site n’a pas démarré. "
        "Réessayez dans quelques minutes.</p>"
    )
    start = _start(trusted=trusted, button="Réessayer")
    return page("Pas de machine disponible", f"{text}{start}")


class Pages:
    """The routes, as a plain function of a request."""

    def __init__(
        self,
        waker: Waker,
        password: str,
        *,
        clock: Callable[[], float] = time.time,
        attempts: Attempts | None = None,
        art: Sequence[Mapping[str, str]] = (),
        art_folder: Path | None = None,
    ) -> None:
        self.waker = waker
        self._password = password
        self._clock = clock
        self._attempts = attempts or Attempts(clock)
        self._art = art
        self._art_folder = art_folder
        self._art_names = {f"/{ART_FOLDER}/{work['image']}.jpg" for work in art}

    def _trusted(self, header: str) -> bool:
        """The browser gave the password in the last hour."""
        for part in header.split(";"):
            name, _, value = part.strip().partition("=")
            if name == COOKIE:
                return cookie_ok(value, self._password, self._clock())
        return False

    def _to_site(self, *, trusted: bool) -> Answer:
        site = self.waker.target.site_url
        if not trusted:
            return Answer(302, location=site)
        token = make_pass(self._password, self._clock() + PASS_SECONDS)
        return Answer(302, location=f"{site}{PASS_PATH}?pass={quote(token)}")

    def _shown(self, status: Status, *, trusted: bool) -> Answer:
        if status is Status.READY:
            return self._to_site(trusted=trusted)
        if status in WAITS:
            return Answer(303, location="/attente")
        if status is Status.OFF:
            return off_page(trusted=trusted)
        if status is Status.NO_STOCK:
            return no_stock_page(trusted=trusted)
        title, body = REFUSED_PAGES[status]
        return page(title, body, head=_refresh("/", RELOAD_S) if status is Status.BUSY else "")

    def respond(
        self, method: str, path: str, address: str, body: bytes, cookie: str = ""
    ) -> Answer:
        trusted = self._trusted(cookie)
        routes: dict[tuple[str, str], Callable[[], Answer]] = {
            ("POST", "/"): lambda: self._try_password(address, body),
            ("POST", "/allumer"): lambda: self._one_click(trusted=trusted),
            ("GET", "/"): lambda: self._shown(self.waker.status(), trusted=trusted),
            ("GET", "/attente"): self._waiting,
            ("GET", "/entrer"): lambda: self._enter(trusted=trusted),
            ("GET", "/etat"): self._state,
            ("GET", "/sante"): lambda: Answer(200, b"ok"),
        }
        route = routes.get((method, path))
        if route is not None:
            return route()
        if method == "GET" and path in self._art_names:
            return self._image(path)
        text = '<p>Cette adresse n’existe pas.</p><p><a class="bouton" href="/">Revenir</a></p>'
        return page("Page introuvable", text, status=404)

    def _one_click(self, *, trusted: bool) -> Answer:
        if not trusted:
            return Answer(303, location="/")
        return self._shown(self.waker.wake(), trusted=True)

    def _enter(self, *, trusted: bool) -> Answer:
        """Where the waiting page goes once the site answers: a plain visit, not a form's
        redirect, so `form-action` does not stop it on the way to the site."""
        if self.waker.status() is Status.READY:
            return self._to_site(trusted=trusted)
        return Answer(303, location="/attente")

    def _waiting(self) -> Answer:
        status = self.waker.status()
        if status not in STAGES:
            return Answer(303, location="/")
        first = random.randrange(len(self._art)) if self._art else 0
        since = self.waker.waiting_since()
        return waiting_page(STAGES[status], since, self._clock(), self._art, first)

    def _image(self, path: str) -> Answer:
        """Only the names in the notes reach the disk. A browser keeps it: it never changes."""
        name = path.rsplit("/", 1)[1]
        try:
            assert self._art_folder is not None
            data = (self._art_folder / name).read_bytes()
        except (AssertionError, OSError):
            return Answer(404)
        return Answer(200, data, content_type="image/jpeg", cache=ART_CACHE, binary=True)

    def _state(self) -> Answer:
        """For the waiting page's script. The pass never goes here: it comes from `/entrer`."""
        status = self.waker.status()
        stage = "unknown" if status is Status.UNKNOWN else STAGES.get(status, "other")
        waited = None
        if stage in STILL:
            since = self.waker.waiting_since()
            waited = None if since is None else int(max(0.0, self._clock() - since))
        state = (
            {"stage": stage}
            if stage in {"unknown", "other"}
            else {
                "stage": stage,
                "waited": waited,
            }
        )
        return Answer(200, json.dumps(state).encode(), content_type="application/json")

    def _try_password(self, address: str, body: bytes) -> Answer:
        if not self._attempts.allow(address):
            return off_page("Trop d’essais. Réessayez dans une minute.", status=429)
        given = parse_qs(body.decode("utf-8", "replace")).get("password", [""])[0]
        if not hmac.compare_digest(given.strip().encode(), self._password.encode()):
            return off_page("Mot de passe incorrect.", status=403)
        token = make_cookie(self._password, self._clock() + COOKIE_SECONDS)
        cookie = (
            f"{COOKIE}={token}; Path=/; Max-Age={COOKIE_SECONDS:.0f}; HttpOnly; Secure; "
            "SameSite=Lax"
        )
        return replace(self._shown(self.waker.wake(), trusted=True), cookie=cookie)


# --- the function ------------------------------------------------------------------------------

#: Nothing loads and nothing runs, but for one script on the waiting page.
POLICY = (
    "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
    "base-uri 'none'; frame-ancestors 'none'"
)
SCRIPT_POLICY = f"{POLICY}; script-src 'sha256-{SCRIPT_HASH}'; connect-src 'self'; img-src 'self'"


def _visitor(headers: Mapping[str, str]) -> str:
    """The address to limit. Scaleway overwrites `X-Real-Ip`; `X-Forwarded-For` keeps whatever
    the visitor sent in front of it (both checked on a real function, 2026-11-05)."""
    return headers.get("x-real-ip", "unknown")


def _body(event: Mapping[str, object]) -> bytes:
    body = str(event.get("body") or "")
    if event.get("isBase64Encoded"):
        return base64.b64decode(body)
    return body.encode()


def answer_event(pages: Pages, event: Mapping[str, object]) -> dict[str, object]:
    """One request, as Scaleway hands it over and as it wants the answer back."""
    method, path = str(event.get("httpMethod")), str(event.get("path"))
    try:
        body = _body(event)
    except ValueError:
        body = b""
    if len(body) > MAX_BODY_BYTES:
        answer = page("Requête trop grande", "<p>Cette requête est trop grande.</p>", status=413)
    else:
        headers = {
            k.lower(): v for k, v in cast("dict[str, str]", event.get("headers") or {}).items()
        }
        answer = pages.respond(method, path, _visitor(headers), body, headers.get("cookie", ""))
    logger.info("%s %s %d", method, path, answer.status)
    shown = {
        "Content-Type": answer.content_type,
        "Cache-Control": answer.cache,
        "Content-Security-Policy": SCRIPT_POLICY if answer.script else POLICY,
        "Referrer-Policy": "no-referrer",
    }
    if answer.location is not None:
        shown["Location"] = answer.location
    if answer.cookie is not None:
        shown["Set-Cookie"] = answer.cookie
    if answer.binary:
        encoded = base64.b64encode(answer.body).decode()
        return {
            "statusCode": answer.status,
            "headers": shown,
            "body": encoded,
            "isBase64Encoded": True,
        }
    return {"statusCode": answer.status, "headers": shown, "body": answer.body.decode()}


def read_art(folder: Path) -> list[dict[str, str]]:
    """The notes on the works. Without them the waiting page simply shows none."""
    try:
        return cast("list[dict[str, str]]", json.loads((folder / ART_FILE).read_text("utf-8")))
    except (OSError, ValueError):
        logger.warning("no readable %s: no works on the waiting page", ART_FILE)
        return []


def pages_from(environment: Mapping[str, str], here: Path = Path(__file__).parent) -> Pages:
    """The page, from what `miroir demo wake` set on the function. A missing value raises: the
    page does not start half set up."""
    password = environment["WAKE_PASSWORD"]
    if not password:
        msg = "no password: the page would open for anyone"
        raise ValueError(msg)
    target = Target(
        environment["WAKE_SERVER_ID"],
        environment["WAKE_ZONE"],
        environment["WAKE_SITE_URL"],
        environment["WAKE_TYPE"],
    )
    store = ObjectStore(
        environment["WAKE_ACCESS_KEY"],
        environment["WAKE_SECRET_KEY"],
        environment["WAKE_REGION"],
        environment["WAKE_BUCKET"],
    )
    machine = Scaleway(environment["WAKE_SECRET_KEY"], target.zone, target.server_id)
    art = read_art(here)
    return Pages(Waker(store, machine, target), password, art=art, art_folder=here / ART_FOLDER)


@cache
def live_pages() -> Pages:
    """One per instance: the password limiter lasts as long as it does."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return pages_from(os.environ)  # noqa: TID251 (this file imports nothing of miroir)


def handle(event: Mapping[str, object], _context: object) -> dict[str, object]:
    """The function's entry point (`wake_server.handle`)."""
    return answer_event(live_pages(), event)
