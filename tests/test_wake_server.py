"""The wake page (`miroir.jobs.wake_server`): password, rate limit, cap, double wake, what its
journal holds. A fake machine in memory; no network."""

from __future__ import annotations

import ast
import json
import logging
import socket
import sys
import threading
import time
from email.message import Message
from io import BytesIO
from pathlib import Path
from typing import cast
from urllib.error import HTTPError, URLError
from urllib.parse import quote

import pytest

from miroir.jobs import wake_server
from miroir.jobs.wake_server import (
    ATTEMPTS_ALL,
    ATTEMPTS_PER_ADDRESS,
    BUDGET_FILE,
    JOURNAL_FILE,
    START_GRACE_S,
    Budget,
    Handler,
    NoAnswerError,
    ObjectStore,
    Pages,
    RefusedError,
    Scaleway,
    Seen,
    Session,
    Status,
    StorageError,
    Target,
    Waker,
    read_budget,
    session_eur,
    sessions_from,
)

PASSWORD = "k7rq-m2xp-9fha"
SITE = "https://51-159-130-27.sslip.io"
TARGET = Target("s1", "fr-par-2", SITE, "L4-1-24G")
FULL = 8 * 0.79


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeMachine:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.state = "stopped"
        self.changed: float | None = clock.now - 3600
        self.kind = "L4-1-24G"
        self.stock = True
        self.calls = 0
        self.fail_with: Exception | None = None

    def look(self) -> Seen:
        return Seen(self.state, self.changed, self.kind)

    def power_on(self) -> None:
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        if not self.stock:
            raise RefusedError(412, "out_of_stock", "out of stock")
        self.state = "starting"

    def run(self) -> None:
        self.state, self.changed = "running", self.clock.now

    def stop(self) -> None:
        self.state, self.changed = "stopped", self.clock.now


class Rig:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.clock = Clock()
        self.machine = FakeMachine(self.clock)
        self.up = False
        self.waker = Waker(folder, self.machine, TARGET, probe=lambda _: self.up, clock=self.clock)
        self.pages = Pages(self.waker, PASSWORD, clock=self.clock)
        self.budget()
        self.waker.look()

    def budget(self, **changes: float) -> None:
        values = {
            "spent_eur": 10.0,
            "cap_eur": 95.0,
            "rest_eur_per_hour": 0.0,
            "sent_at": self.clock.now,
            "billed_through": 0.0,
            "session_hours": 8.0,
            "eur_per_hour": 0.79,
            **changes,
        }
        (self.folder / BUDGET_FILE).write_text(json.dumps(values))

    def login(self, password: str = PASSWORD, address: str = "1.2.3.4") -> wake_server.Answer:
        body = f"password={quote(password)}".encode()
        return self.pages.respond("POST", "/", address, body)

    def get(self, path: str = "/") -> wake_server.Answer:
        return self.pages.respond("GET", path, "1.2.3.4", b"")

    def sessions(self) -> list[Session]:
        return self.waker.journal.sessions()


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


def text(answer: wake_server.Answer) -> str:
    return answer.body.decode()


def test_the_file_uses_the_standard_library_only() -> None:
    tree = ast.parse(Path(wake_server.__file__).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            names.add(node.module.split(".")[0])
    assert names <= sys.stdlib_module_names, names - sys.stdlib_module_names


# --- the password ------------------------------------------------------------------------------


def test_a_visit_shows_the_form_and_powers_nothing_on(rig: Rig) -> None:
    answer = rig.get()
    assert answer.status == 200
    assert 'type="password"' in text(answer)
    assert "environ 5 minutes" in text(answer)
    assert rig.machine.calls == 0


@pytest.mark.parametrize("given", ["", "non", PASSWORD + "x", PASSWORD[:-1], "é"])
def test_a_wrong_password_never_powers_on(rig: Rig, given: str) -> None:
    answer = rig.login(given)
    assert answer.status == 403
    assert "Mot de passe incorrect" in text(answer)
    assert rig.machine.calls == 0
    assert rig.sessions() == []


def test_the_right_password_powers_on_and_shows_the_wait(rig: Rig) -> None:
    answer = rig.login()
    assert (answer.status, answer.location) == (303, "/attente")
    assert rig.machine.calls == 1
    waiting = rig.get("/attente")
    assert waiting.status == 200
    assert "Le site s’allume" in text(waiting)
    assert 'http-equiv="refresh"' in text(waiting)


def test_the_password_is_compared_in_constant_time(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[bytes, bytes]] = []

    def spy(given: bytes, expected: bytes) -> bool:
        seen.append((given, expected))
        return False

    monkeypatch.setattr(wake_server.hmac, "compare_digest", spy)
    rig.login("essai")
    assert seen == [(b"essai", PASSWORD.encode())]


def test_only_a_post_to_the_root_can_power_on(rig: Rig) -> None:
    assert rig.pages.respond("POST", "/attente", "1.2.3.4", b"password=x").status == 404
    assert rig.pages.respond("GET", f"/?password={PASSWORD}", "1.2.3.4", b"").status == 404
    assert rig.machine.calls == 0


# --- the rate limit ----------------------------------------------------------------------------


def test_attempts_are_limited_per_address_even_with_the_right_password(rig: Rig) -> None:
    for _ in range(ATTEMPTS_PER_ADDRESS):
        assert rig.login("non").status == 403
    refused = rig.login()
    assert refused.status == 429
    assert "Trop d’essais" in text(refused)
    assert rig.machine.calls == 0
    assert rig.login(address="5.6.7.8").status == 303  # another address is not held back


def test_attempts_come_back_after_a_minute(rig: Rig) -> None:
    for _ in range(ATTEMPTS_PER_ADDRESS):
        rig.login("non")
    rig.clock.now += 60
    assert rig.login().status == 303


def test_many_addresses_together_are_limited_too(rig: Rig) -> None:
    for n in range(ATTEMPTS_ALL):
        assert rig.login("non", address=f"10.0.0.{n}").status == 403
    assert rig.login(address="10.0.1.1").status == 429
    assert rig.machine.calls == 0


# --- the cap -----------------------------------------------------------------------------------


def test_a_wake_that_could_pass_the_cap_is_refused_and_the_page_says_so(rig: Rig) -> None:
    rig.budget(spent_eur=95.0 - FULL + 0.01)
    answer = rig.login()
    assert answer.status == 200
    assert "Budget atteint" in text(answer)
    assert "password" not in text(answer)
    assert rig.machine.calls == 0
    assert rig.sessions() == []
    assert "Budget atteint" in text(rig.get())


def test_a_wake_that_just_fits_the_cap_goes_through(rig: Rig) -> None:
    rig.budget(spent_eur=95.0 - FULL - 0.01)
    assert rig.login().status == 303
    assert rig.machine.calls == 1


def test_storage_since_the_mac_wrote_counts_towards_the_cap(rig: Rig) -> None:
    rig.budget(spent_eur=95.0 - FULL - 0.5, rest_eur_per_hour=0.05)
    rig.clock.now += 11 * 3600  # €0.55 of storage the ledger does not hold yet
    assert "Budget atteint" in text(rig.login())
    assert rig.machine.calls == 0


def test_its_own_sessions_count_towards_the_cap(rig: Rig) -> None:
    rig.budget(spent_eur=95.0 - FULL - 1.0)
    rig.login()
    rig.machine.run()
    rig.clock.now += 2 * 3600
    rig.machine.stop()
    rig.clock.now += START_GRACE_S
    rig.waker.look()
    assert "Budget atteint" in text(rig.login(address="5.6.7.8"))
    assert rig.machine.calls == 1


def test_sessions_the_ledger_holds_are_not_counted_twice() -> None:
    session = Session(100.0, "L4-1-24G", end=100.0 + 3600)
    budget = Budget(10.0, 95.0, 0.0, 100.0, 0.0, 8.0, 0.79)
    assert budget.owed([session], 4000.0) == pytest.approx(10.79)
    billed = Budget(10.79, 95.0, 0.0, 100.0, 100.0, 8.0, 0.79)
    assert billed.owed([session], 4000.0) == pytest.approx(10.79)


def test_cancelled_sessions_cost_nothing() -> None:
    session = Session(100.0, "L4-1-24G", cancelled=True)
    assert Budget(10.0, 95.0, 0.0, 100.0, 0.0, 8.0, 0.79).owed([session], 200.0) == 10.0


@pytest.mark.parametrize("content", [None, "", "not json", "{}", '{"spent_eur": "x"}'])
def test_without_a_readable_budget_it_refuses(rig: Rig, content: str | None) -> None:
    path = rig.folder / BUDGET_FILE
    path.unlink()
    if content is not None:
        path.write_text(content)
    assert read_budget(path) is None
    assert "Budget atteint" in text(rig.login())
    assert rig.machine.calls == 0


# --- powering on once --------------------------------------------------------------------------


def test_a_second_click_does_not_power_on_twice(rig: Rig) -> None:
    rig.login()
    assert rig.login().location == "/attente"
    assert rig.login(address="5.6.7.8").location == "/attente"
    assert rig.machine.calls == 1
    assert len(rig.sessions()) == 1


def test_a_second_click_before_scaleway_moves_does_not_power_on_twice(rig: Rig) -> None:
    rig.login()
    rig.machine.state = "stopped"  # Scaleway accepted, and still says stopped
    rig.clock.now += 5
    assert rig.login(address="5.6.7.8").location == "/attente"
    assert rig.machine.calls == 1


def test_two_visitors_at_once_power_on_once(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    look = rig.machine.look

    def slow_look() -> Seen:
        seen = look()
        time.sleep(0.01)  # both would see "stopped" without the lock
        return seen

    monkeypatch.setattr(rig.machine, "look", slow_look)
    threads = [
        threading.Thread(target=rig.login, kwargs={"address": f"10.0.0.{n}"}) for n in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert rig.machine.calls == 1
    assert len(rig.sessions()) == 1


def test_when_the_site_answers_visitors_go_there_without_a_password(rig: Rig) -> None:
    rig.login()
    rig.machine.run()
    rig.up = True
    rig.waker.look()
    for path in ("/", "/attente"):
        answer = rig.get(path)
        assert (answer.status, answer.location) == (302, SITE)


def test_a_machine_powered_on_from_the_mac_is_waited_for_not_started(rig: Rig) -> None:
    rig.machine.run()
    rig.waker.look()
    assert rig.get().location == "/attente"
    assert rig.login().location == "/attente"
    assert rig.machine.calls == 0
    assert rig.sessions() == []
    rig.up = True
    rig.waker.look()
    assert rig.login(address="5.6.7.8").location == "/attente"  # the form stays on its origin
    assert rig.get("/attente").location == SITE


def test_a_machine_shutting_down_is_not_powered_on(rig: Rig) -> None:
    rig.machine.state = "stopping"
    rig.waker.look()
    assert "s’éteint" in text(rig.get())
    assert "s’éteint" in text(rig.login())
    assert rig.machine.calls == 0


def test_only_the_expected_type_powers_on(rig: Rig) -> None:
    rig.machine.kind = "POP2-HM-12C-96G"  # `demo up` left it on the fallback
    rig.waker.look()
    assert "configuration habituelle" in text(rig.login())
    assert rig.machine.calls == 0


# --- no stock ----------------------------------------------------------------------------------


def test_no_stock_says_so_and_offers_trying_again(rig: Rig) -> None:
    rig.machine.stock = False
    answer = rig.login()
    assert "Pas de machine disponible" in text(answer)
    assert "Réessayer" in text(answer)
    assert [s.cancelled for s in rig.sessions()] == [True]
    assert "Pas de machine disponible" in text(rig.get("/"))
    assert rig.get("/attente").location == "/"
    rig.machine.stock = True
    rig.clock.now += 60
    assert rig.login().location == "/attente"
    assert rig.machine.calls == 2
    assert [s.cancelled for s in rig.sessions()] == [True, False]


def test_a_power_on_that_fails_after_scaleway_accepted_it_says_so_too(rig: Rig) -> None:
    rig.login()
    rig.clock.now += 30
    rig.machine.stop()  # no machine after all: back to stopped, never running
    rig.clock.now += START_GRACE_S
    rig.waker.look()
    assert "Pas de machine disponible" in text(rig.get("/"))


def test_another_refusal_is_said_plainly(rig: Rig) -> None:
    rig.machine.fail_with = RefusedError(403, "permissions_denied", "no")
    assert "Service indisponible" in text(rig.login())
    assert [s.cancelled for s in rig.sessions()] == [True]


def test_no_answer_to_a_power_on_keeps_the_session_until_scaleway_says(rig: Rig) -> None:
    rig.machine.fail_with = NoAnswerError("timeout")
    assert rig.login().location == "/attente"
    assert rig.sessions()[0].cancelled is False
    rig.clock.now += START_GRACE_S
    rig.waker.look()  # it never moved: the request did not go through
    assert rig.sessions()[0].cancelled is True


def test_when_scaleway_cannot_be_reached_the_page_says_so(rig: Rig) -> None:
    def fails() -> Seen:
        raise NoAnswerError("timeout")

    rig.machine.look = fails
    rig.waker.look()
    assert "Service indisponible" in text(rig.get())
    assert "Service indisponible" in text(rig.login())
    assert rig.machine.calls == 0


# --- the journal -------------------------------------------------------------------------------


def test_the_start_is_on_disk_before_scaleway_is_asked(rig: Rig) -> None:
    lines: list[str] = []
    journal = rig.folder / JOURNAL_FILE

    def power_on() -> None:
        lines.extend(journal.read_text().splitlines())

    rig.machine.power_on = power_on
    rig.login()
    assert json.loads(lines[0])["start"] == rig.clock.now


def test_a_finished_session_takes_its_end_from_scaleways_time(rig: Rig) -> None:
    before = rig.machine.changed
    rig.login()
    start = rig.clock.now
    rig.clock.now += 300
    rig.machine.run()
    rig.waker.look()
    rig.clock.now += 3600
    rig.machine.stop()
    stopped = rig.clock.now
    rig.clock.now += 45  # the next look comes a little later
    rig.waker.look()
    assert rig.sessions() == [
        Session(start, "L4-1-24G", before_stop=before, end=stopped),
    ]
    rig.waker.look()  # once
    assert len((rig.folder / JOURNAL_FILE).read_text().splitlines()) == 2


def test_the_session_stays_open_through_the_first_moments_of_stopped(rig: Rig) -> None:
    rig.login()
    rig.machine.state = "stopped"
    rig.clock.now += START_GRACE_S - 1
    rig.waker.look()
    assert rig.sessions()[0].end is None
    assert rig.sessions()[0].cancelled is False


def test_a_wake_after_a_restart_keeps_the_open_session(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.login()
    again = Waker(tmp_path, rig.machine, TARGET, probe=lambda _: False, clock=rig.clock)
    again.look()
    assert again.wake() is Status.WAITING
    assert rig.machine.calls == 1


def test_a_session_costs_what_the_ledger_will_bill() -> None:
    session = Session(0.0, "L4-1-24G", end=61.0)
    assert session_eur(session, 500.0, 0.6) == pytest.approx(0.02)  # two minutes
    assert session_eur(Session(0.0, "L4-1-24G"), 0.0, 0.6) == pytest.approx(0.01)  # at least one


def test_a_line_cut_short_by_a_crash_is_skipped_and_never_glued_to_the_next(rig: Rig) -> None:
    (rig.folder / JOURNAL_FILE).write_text('{"start": 1.0, "type": "L4-1-24G"')
    rig.login()
    assert [s.start for s in rig.sessions()] == [rig.clock.now]


def test_journal_lines_read_back() -> None:
    lines = [
        '{"start": 1.0, "type": "L4", "before_stop": 0.5}',
        '{"end": 2.0, "of": 1.0}',
        '{"start": 3.0, "type": "L4", "before_stop": null}',
        '{"cancelled": 3.0}',
        '{"end": 2.0, "of": 99.0}',
    ]
    assert sessions_from(lines) == [
        Session(1.0, "L4", 0.5, 2.0),
        Session(3.0, "L4", cancelled=True),
    ]


# --- over HTTP ---------------------------------------------------------------------------------


def serve_once(rig: Rig, raw: bytes) -> bytes:
    """One request through the real handler, over a socket pair."""

    class Bound(Handler):
        pages = rig.pages

    ours, theirs = socket.socketpair()
    ours.sendall(raw)
    ours.shutdown(socket.SHUT_WR)
    Bound(theirs, ("127.0.0.1", 1), cast("wake_server.ThreadingHTTPServer", None))
    theirs.close()
    got = b""
    while chunk := ours.recv(65536):
        got += chunk
    ours.close()
    return got


def post(body: bytes, forwarded: str = "81.1.1.1") -> bytes:
    head = (
        f"POST /?password=dans-l-adresse HTTP/1.0\r\nX-Forwarded-For: {forwarded}\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    )
    return head.encode() + body


def test_neither_the_password_nor_the_key_reaches_the_log(
    rig: Rig, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    got = serve_once(rig, post(f"password={PASSWORD}".encode()))
    assert got.startswith(b"HTTP/1.0 303")
    serve_once(rig, post(b"password=mauvais-essai"))
    assert PASSWORD not in caplog.text
    assert "mauvais-essai" not in caplog.text
    assert "dans-l-adresse" not in caplog.text
    assert "POST / 303" in caplog.text


def test_the_answers_forbid_scripts_and_framing(rig: Rig) -> None:
    got = serve_once(rig, b"GET / HTTP/1.0\r\n\r\n")
    assert b"Content-Security-Policy: default-src 'none'" in got
    assert b"Cache-Control: no-store" in got


def test_the_limit_counts_the_visitor_caddy_names(rig: Rig) -> None:
    for _ in range(ATTEMPTS_PER_ADDRESS):
        serve_once(rig, post(b"password=non", "6.6.6.6, 81.1.1.1"))
    assert serve_once(rig, post(b"password=non", "7.7.7.7, 81.1.1.1")).startswith(b"HTTP/1.0 429")
    assert serve_once(rig, post(b"password=non", "81.1.1.2")).startswith(b"HTTP/1.0 403")


def test_a_big_body_is_refused_before_it_is_read(rig: Rig) -> None:
    raw = b"POST / HTTP/1.0\r\nContent-Length: 999999\r\n\r\n"
    assert serve_once(rig, raw).startswith(b"HTTP/1.0 413")


# --- Scaleway ----------------------------------------------------------------------------------


class Reply(BytesIO):
    status = 200

    def __enter__(self) -> Reply:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def test_the_key_goes_in_one_header_and_a_power_on_posts_the_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[wake_server.Request] = []

    def urlopen(request: wake_server.Request, timeout: float) -> Reply:
        assert timeout > 0
        requests.append(request)
        return Reply(b"{}")

    monkeypatch.setattr(wake_server, "urlopen", urlopen)
    Scaleway("clef", "fr-par-2", "s1").power_on()
    request = requests[0]
    assert request.full_url.endswith("/instance/v1/zones/fr-par-2/servers/s1/action")
    assert request.get_method() == "POST"
    assert request.data == b'{"action": "poweron"}'
    assert request.get_header("X-auth-token") == "clef"
    assert "clef" not in request.full_url


def test_a_look_reads_the_state_and_scaleways_time(monkeypatch: pytest.MonkeyPatch) -> None:
    server = {
        "server": {
            "state": "stopped",
            "modification_date": "2026-11-04T16:18:28.247032+00:00",
            "commercial_type": "L4-1-24G",
        }
    }
    monkeypatch.setattr(wake_server, "urlopen", lambda *_, **__: Reply(json.dumps(server).encode()))
    seen = Scaleway("clef", "fr-par-2", "s1").look()
    assert seen == Seen("stopped", 1793809108.247032, "L4-1-24G")


def test_out_of_stock_is_told_from_other_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuses(*_: object, **__: object) -> Reply:
        body = BytesIO(b'{"type": "out_of_stock", "message": "no"}')
        raise HTTPError("https://x", 412, "no", cast("Message", {}), body)

    monkeypatch.setattr(wake_server, "urlopen", refuses)
    with pytest.raises(RefusedError) as caught:
        Scaleway("clef", "fr-par-2", "s1").power_on()
    assert caught.value.out_of_stock
    assert "clef" not in str(caught.value)
    assert not RefusedError(403, "permissions_denied", "no").out_of_stock
    assert RefusedError(412, "precondition_failed", "No capacity left").out_of_stock


def test_a_network_failure_says_nothing_of_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(*_: object, **__: object) -> Reply:
        raise URLError("down")

    monkeypatch.setattr(wake_server, "urlopen", fails)
    with pytest.raises(NoAnswerError) as caught:
        Scaleway("clef", "fr-par-2", "s1").look()
    assert "clef" not in str(caught.value)


# --- Object Storage ----------------------------------------------------------------------------

#: 2026-11-05 12:00:00 UTC. The signatures below come from botocore, for these same requests.
SIGNED_AT = 1793880000.0


def store() -> ObjectStore:
    return ObjectStore(
        "SCWACCESS", "clef-secrete", "fr-par", "miroir-wake", clock=lambda: SIGNED_AT
    )


def http_error(status: int, body: bytes) -> HTTPError:
    return HTTPError("https://x", status, "no", cast("Message", {}), BytesIO(body))


def test_a_read_is_signed_as_boto_signs_it(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[wake_server.Request] = []

    def urlopen(request: wake_server.Request, timeout: float) -> Reply:
        assert timeout > 0
        requests.append(request)
        return Reply(b"du contenu")

    monkeypatch.setattr(wake_server, "urlopen", urlopen)
    assert store().read("wakes.jsonl") == b"du contenu"
    request = requests[0]
    assert request.full_url == "https://miroir-wake.s3.fr-par.scw.cloud/wakes.jsonl"
    assert request.get_method() == "GET"
    assert request.get_header("X-amz-date") == "20261105T120000Z"
    authorization = str(request.get_header("Authorization"))
    assert authorization == (
        "AWS4-HMAC-SHA256 Credential=SCWACCESS/20261105/fr-par/s3/aws4_request, "
        "SignedHeaders=host;x-amz-content-sha256;x-amz-date, "
        "Signature=22023fdde599d3a403348d44bdccb56e04345fee09f72bb97e0fc7576f3e99cd"
    )


def test_a_write_is_signed_as_boto_signs_it(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[wake_server.Request] = []

    def urlopen(request: wake_server.Request, timeout: float) -> Reply:
        assert timeout > 0
        requests.append(request)
        return Reply(b"")

    monkeypatch.setattr(wake_server, "urlopen", urlopen)
    store().write("budget.json", b'{"a": 1}')
    request = requests[0]
    assert request.get_method() == "PUT"
    assert request.data == b'{"a": 1}'
    assert str(request.get_header("Authorization")).endswith(
        "Signature=79a53f89422f5712cde1e64c28f215dcd990c2389f1a2ae2e74a8d904c0ef02d"
    )


def test_a_file_that_is_not_there_reads_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(*_: object, **__: object) -> Reply:
        raise http_error(404, b"<Error><Code>NoSuchKey</Code></Error>")

    monkeypatch.setattr(wake_server, "urlopen", urlopen)
    assert store().read("wakes.jsonl") is None


@pytest.mark.parametrize(
    "failure",
    [
        http_error(404, b"<Error><Code>NoSuchBucket</Code></Error>"),
        http_error(403, b"<Error><Code>AccessDenied</Code></Error>"),
        http_error(503, b""),
        URLError("down"),
        TimeoutError(),
    ],
)
def test_a_store_that_fails_is_never_taken_for_an_empty_one(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def urlopen(*_: object, **__: object) -> Reply:
        raise failure

    monkeypatch.setattr(wake_server, "urlopen", urlopen)
    with pytest.raises(StorageError) as caught:
        store().read("wakes.jsonl")
    assert "clef-secrete" not in str(caught.value)
    with pytest.raises(StorageError):
        store().write("wakes.jsonl", b"x")
