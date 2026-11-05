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
powers the demo machine on, as an L4 only, and shows a waiting page that reloads itself until
the site answers, then sends the visitor there. Each reload is also the page's next look.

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
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from functools import cache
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
    NO_STOCK = "no-stock"
    OVER_BUDGET = "over-budget"
    WRONG_TYPE = "wrong-type"
    BUSY = "busy"
    UNKNOWN = "unknown"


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
        answers = seen.state == "running" and self._probe(self.target.site_url)
        return Status.READY if answers else Status.WAITING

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
        return self._shown(self.waker.wake())


# --- the function ------------------------------------------------------------------------------

SECURITY_HEADERS = {
    "Content-Type": "text/html; charset=utf-8",
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
        "base-uri 'none'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
}


def _visitor(headers: Mapping[str, str]) -> str:
    """The address to limit. Scaleway overwrites `X-Real-Ip`; `X-Forwarded-For` keeps whatever
    the visitor sent in front of it (both checked on a real function, 2026-11-05)."""
    found = {name.lower(): value for name, value in headers.items()}
    return found.get("x-real-ip", "unknown")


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
        headers = cast("dict[str, str]", event.get("headers") or {})
        answer = pages.respond(method, path, _visitor(headers), body)
    logger.info("%s %s %d", method, path, answer.status)
    shown = dict(SECURITY_HEADERS)
    if answer.location is not None:
        shown["Location"] = answer.location
    return {"statusCode": answer.status, "headers": shown, "body": answer.body.decode()}


def pages_from(environment: Mapping[str, str]) -> Pages:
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
    return Pages(Waker(store, machine, target), password)


@cache
def live_pages() -> Pages:
    """One per instance: the password limiter lasts as long as it does."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return pages_from(os.environ)  # noqa: TID251 (this file imports nothing of miroir)


def handle(event: Mapping[str, object], _context: object) -> dict[str, object]:
    """The function's entry point (`wake_server.handle`)."""
    return answer_event(live_pages(), event)
