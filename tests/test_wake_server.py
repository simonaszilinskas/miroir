"""The wake page (`miroir.jobs.wake_server`): password, rate limit, cap, double wake, what its
journal holds, and that a new instance knows all of it. A fake machine and a store in memory;
no network."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import logging
import re
import sys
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
    FAILURE_SHOWN_S,
    JOURNAL_FILE,
    MAX_BODY_BYTES,
    START_GRACE_S,
    Attempts,
    Budget,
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
    answer_event,
    pages_from,
    read_budget,
    session_eur,
    sessions_from,
)
from tests.helpers import MemoryStore

PASSWORD = "k7rq-m2xp-9fha"  # gitleaks:allow (made up for the tests)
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
    def __init__(self) -> None:
        self.store = MemoryStore()
        self.clock = Clock()
        self.machine = FakeMachine(self.clock)
        self.up = False
        self.cold()
        self.budget()

    def cold(self) -> None:
        """A new instance: nothing carries over but the store and Scaleway."""
        self.waker = Waker(
            self.store, self.machine, TARGET, probe=lambda _: self.up, clock=self.clock
        )
        self.pages = Pages(self.waker, PASSWORD, clock=self.clock)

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
        self.store.files[BUDGET_FILE] = json.dumps(values).encode()

    def login(self, password: str = PASSWORD, address: str = "1.2.3.4") -> wake_server.Answer:
        body = f"password={quote(password)}".encode()
        return self.pages.respond("POST", "/", address, body)

    def get(self, path: str = "/", cookie: str = "") -> wake_server.Answer:
        return self.pages.respond("GET", path, "1.2.3.4", b"", cookie)

    def post(self, path: str, cookie: str = "") -> wake_server.Answer:
        return self.pages.respond("POST", path, "1.2.3.4", b"", cookie)

    def cookie(self) -> str:
        """What the browser sends back after the right password."""
        answer = self.login()
        assert answer.cookie is not None
        return answer.cookie.split(";")[0]

    def state(self, cookie: str = "") -> dict[str, object]:
        return cast("dict[str, object]", json.loads(self.get("/etat", cookie).body))

    def sessions(self) -> list[Session]:
        return self.waker.journal.sessions()


@pytest.fixture
def rig() -> Rig:
    return Rig()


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
    rig.waker.status()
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
    del rig.store.files[BUDGET_FILE]
    if content is not None:
        rig.store.files[BUDGET_FILE] = content.encode()
    assert read_budget(rig.store) is None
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


def test_two_wakes_never_power_on_twice_even_on_a_new_instance(rig: Rig) -> None:
    rig.login()
    rig.machine.state = "stopped"  # Scaleway accepted, and still says stopped
    rig.cold()
    assert rig.login(address="5.6.7.8").location == "/attente"
    rig.machine.state = "starting"
    rig.cold()
    assert rig.login(address="9.9.9.9").location == "/attente"
    assert rig.machine.calls == 1
    assert len(rig.sessions()) == 1


def test_when_the_site_answers_visitors_go_there_without_a_password(rig: Rig) -> None:
    rig.login()
    rig.machine.run()
    rig.up = True
    rig.waker.status()
    for path in ("/", "/entrer"):
        answer = rig.get(path)
        assert (answer.status, answer.location) == (302, SITE)


def test_a_machine_powered_on_from_the_mac_is_waited_for_not_started(rig: Rig) -> None:
    rig.machine.run()
    rig.waker.status()
    assert rig.get().location == "/attente"
    assert rig.login().location == "/attente"
    assert rig.machine.calls == 0
    assert rig.sessions() == []
    rig.up = True
    rig.waker.status()
    assert rig.login(address="5.6.7.8").location == "/attente"  # the form stays on its origin
    assert rig.get("/attente").status == 200
    assert rig.get("/entrer").location == SITE


def test_a_machine_shutting_down_is_not_powered_on(rig: Rig) -> None:
    rig.machine.state = "stopping"
    rig.waker.status()
    assert "s’éteint" in text(rig.get())
    assert "s’éteint" in text(rig.login())
    assert rig.machine.calls == 0


def test_only_the_expected_type_powers_on(rig: Rig) -> None:
    rig.machine.kind = "POP2-HM-12C-96G"  # `demo up` left it on the fallback
    rig.waker.status()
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
    rig.waker.status()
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
    rig.waker.status()  # it never moved: the request did not go through
    assert rig.sessions()[0].cancelled is True


def test_when_scaleway_cannot_be_reached_the_page_says_so(rig: Rig) -> None:
    def fails() -> Seen:
        raise NoAnswerError("timeout")

    rig.machine.look = fails
    rig.waker.status()
    assert "Service indisponible" in text(rig.get())
    assert "Service indisponible" in text(rig.login())
    assert rig.machine.calls == 0


# --- the journal -------------------------------------------------------------------------------


def test_the_start_is_stored_before_scaleway_is_asked(rig: Rig) -> None:
    lines: list[str] = []

    def power_on() -> None:
        lines.extend(rig.store.files[JOURNAL_FILE].decode().splitlines())

    rig.machine.power_on = power_on
    rig.login()
    assert json.loads(lines[0])["start"] == rig.clock.now


def test_a_finished_session_takes_its_end_from_scaleways_time(rig: Rig) -> None:
    before = rig.machine.changed
    rig.login()
    start = rig.clock.now
    rig.clock.now += 300
    rig.machine.run()
    rig.waker.status()
    rig.clock.now += 3600
    rig.machine.stop()
    stopped = rig.clock.now
    rig.clock.now += 45  # the next look comes a little later
    rig.waker.status()
    assert rig.sessions() == [
        Session(start, "L4-1-24G", before_stop=before, end=stopped),
    ]
    rig.waker.status()  # once
    assert len(rig.store.files[JOURNAL_FILE].splitlines()) == 2


def test_the_session_stays_open_through_the_first_moments_of_stopped(rig: Rig) -> None:
    rig.login()
    rig.machine.state = "stopped"
    rig.clock.now += START_GRACE_S - 1
    rig.waker.status()
    assert rig.sessions()[0].end is None
    assert rig.sessions()[0].cancelled is False


def test_a_session_costs_what_the_ledger_will_bill() -> None:
    session = Session(0.0, "L4-1-24G", end=61.0)
    assert session_eur(session, 500.0, 0.6) == pytest.approx(0.02)  # two minutes
    assert session_eur(Session(0.0, "L4-1-24G"), 0.0, 0.6) == pytest.approx(0.01)  # at least one


def test_a_line_cut_short_is_skipped_and_never_glued_to_the_next(rig: Rig) -> None:
    rig.store.files[JOURNAL_FILE] = b'{"start": 1.0, "type": "L4-1-24G"'
    rig.login()
    assert [s.start for s in rig.sessions()] == [rig.clock.now]


def test_journal_lines_read_back() -> None:
    lines = [
        '{"start": 1.0, "type": "L4", "before_stop": 0.5}',
        '{"end": 2.0, "of": 1.0}',
        '{"start": 3.0, "type": "L4", "before_stop": null}',
        '{"cancelled": 3.0, "failed": 3.5}',
        '{"end": 2.0, "of": 99.0}',
    ]
    assert sessions_from(lines) == [
        Session(1.0, "L4", 0.5, 2.0),
        Session(3.0, "L4", cancelled=True, failed=3.5),
    ]


# --- one password only -------------------------------------------------------------------------


def pass_in(location: str | None) -> str:
    assert location is not None
    assert location.startswith(f"{SITE}{wake_server.PASS_PATH}?pass=")
    return location.split("=", 1)[1]


def test_the_right_password_leaves_a_cookie_the_browser_keeps_to_itself(rig: Rig) -> None:
    cookie = rig.login().cookie
    assert cookie is not None
    name, _, attributes = cookie.partition(";")
    assert name.startswith(f"{wake_server.COOKIE}=")
    assert wake_server.cookie_ok(name.split("=")[1], PASSWORD, rig.clock.now + 3599)
    assert not wake_server.cookie_ok(name.split("=")[1], PASSWORD, rig.clock.now + 3601)
    for part in ("Path=/", "Max-Age=3600", "HttpOnly", "Secure", "SameSite=Lax"):
        assert part in attributes
    assert PASSWORD not in cookie


def test_a_wrong_password_leaves_no_cookie(rig: Rig) -> None:
    assert rig.login("non").cookie is None


def test_when_the_site_is_ready_the_cookie_gets_a_short_pass(rig: Rig) -> None:
    cookie = rig.cookie()
    rig.machine.run()
    rig.up = True
    answer = rig.get("/entrer", cookie)
    assert answer.status == 302
    token = pass_in(answer.location)
    assert wake_server.pass_ok(token, PASSWORD, rig.clock.now + 60)
    assert not wake_server.pass_ok(token, PASSWORD, rig.clock.now + 61)


def test_without_the_cookie_no_pass_is_ever_given(rig: Rig) -> None:
    rig.login()
    assert rig.get("/attente").status == 200
    rig.machine.run()
    rig.up = True
    for path in ("/", "/attente", "/entrer", "/etat"):
        answer = rig.get(path)
        assert "pass=" not in str(answer.location)
        assert b"pass=" not in answer.body


@pytest.mark.parametrize(
    "cookie",
    [
        f"{wake_server.COOKIE}=faux",
        f"{wake_server.COOKIE}={wake_server.make_cookie('autre', 2e6)}",
        f"{wake_server.COOKIE}={wake_server.make_cookie(PASSWORD, 1.0)}",
        f"{wake_server.COOKIE}={wake_server.make_pass(PASSWORD, 2e6)}",
        f"un-autre={wake_server.make_cookie(PASSWORD, 2e6)}",
    ],
)
def test_a_bad_cookie_is_no_cookie(rig: Rig, cookie: str) -> None:
    rig.machine.run()
    rig.up = True
    assert rig.get("/entrer", cookie).location == SITE
    rig.machine.state = "stopped"
    assert 'type="password"' in text(rig.get("/", cookie))
    assert rig.post("/allumer", cookie).location == "/"
    assert rig.machine.calls == 0


def test_a_cookie_among_others_is_found(rig: Rig) -> None:
    cookie = rig.cookie()
    rig.machine.run()
    rig.up = True
    pass_in(rig.get("/entrer", f"a=1; {cookie}; b=2").location)


def test_a_valid_cookie_turns_the_site_on_with_one_click(rig: Rig) -> None:
    cookie = rig.cookie()
    rig.machine.stop()
    rig.clock.now += FAILURE_SHOWN_S + START_GRACE_S  # still inside the hour
    page_shown = text(rig.get("/", cookie))
    assert 'type="password"' not in page_shown
    assert 'action="/allumer"' in page_shown
    assert "Allumer le site" in page_shown
    assert rig.post("/allumer", cookie).location == "/attente"
    assert rig.machine.calls == 2


def test_the_one_click_keeps_every_refusal(rig: Rig) -> None:
    cookie = rig.cookie()
    rig.machine.stop()
    rig.clock.now += FAILURE_SHOWN_S + START_GRACE_S
    rig.budget(spent_eur=95.0, sent_at=rig.clock.now)
    assert "Budget atteint" in text(rig.get("/", cookie))
    assert "Budget atteint" in text(rig.post("/allumer", cookie))
    assert rig.machine.calls == 1


def test_no_stock_offers_the_one_click_too(rig: Rig) -> None:
    cookie = rig.cookie()
    rig.machine.stop()
    rig.clock.now += FAILURE_SHOWN_S + START_GRACE_S
    rig.machine.stock = False
    answer = rig.post("/allumer", cookie)
    assert "Pas de machine disponible" in text(answer)
    assert 'action="/allumer"' in text(answer)
    assert 'type="password"' not in text(answer)


def test_a_form_never_reaches_another_address_through_a_redirect(rig: Rig) -> None:
    # Browsers apply `form-action` to a form's redirects: the wait page moves on by itself.
    cookie = rig.cookie()
    rig.machine.run()
    rig.up = True
    assert rig.post("/allumer", cookie).location == "/attente"
    answer = rig.get("/attente", cookie)
    assert answer.status == 200
    assert 'content="0;url=/entrer"' in text(answer)


def test_a_visitor_who_comes_while_the_site_is_on_logs_in_at_the_site(rig: Rig) -> None:
    rig.machine.run()
    rig.up = True
    answer = rig.get()
    assert (answer.status, answer.location, answer.cookie) == (302, SITE, None)


# --- the waiting page --------------------------------------------------------------------------


def test_the_state_follows_what_scaleway_and_the_site_say(rig: Rig) -> None:
    rig.login()
    assert rig.state()["stage"] == "machine"
    rig.machine.run()
    assert rig.state()["stage"] == "site"
    rig.up = True
    assert rig.state()["stage"] == "ready"


def test_the_state_says_how_long_the_wait_has_been(rig: Rig) -> None:
    rig.login()
    rig.clock.now += 130
    assert rig.state() == {"stage": "machine", "waited": 130}


def test_a_machine_powered_on_elsewhere_has_no_elapsed_time(rig: Rig) -> None:
    rig.machine.run()
    assert rig.state() == {"stage": "site", "waited": None}


def test_the_state_of_an_off_machine_sends_the_page_back(rig: Rig) -> None:
    assert rig.state()["stage"] == "other"


def test_the_state_treats_a_blip_as_no_news(rig: Rig) -> None:
    rig.login()

    def fails() -> Seen:
        raise NoAnswerError("timeout")

    rig.machine.look = fails
    assert rig.state()["stage"] == "unknown"


def test_the_state_is_json_and_holds_no_pass(rig: Rig) -> None:
    cookie = rig.cookie()
    rig.machine.run()
    rig.up = True
    answer = rig.get("/etat", cookie)
    assert answer.content_type == "application/json"
    assert json.loads(answer.body) == {"stage": "ready", "waited": 0}


def test_the_page_shows_each_stage_and_never_a_percentage(rig: Rig) -> None:
    rig.login()
    first = text(rig.get("/attente"))
    assert 'data-stage="machine"' in first
    assert 'role="status"' in first
    assert 'aria-live="polite"' in first
    assert "<progress" not in first
    assert "%" not in first.split("</style>")[1].split("<script")[0]
    rig.machine.run()
    assert 'data-stage="site"' in text(rig.get("/attente"))


def test_the_page_works_with_no_script(rig: Rig) -> None:
    rig.login()
    page_shown = text(rig.get("/attente"))
    assert (
        '<noscript><meta http-equiv="refresh" content="10;url=/attente"></noscript>' in page_shown
    )


def test_only_the_waiting_page_may_run_its_one_script(rig: Rig) -> None:
    rig.login()
    waiting = answer_event(rig.pages, event(path="/attente"))
    policy = cast("dict[str, str]", waiting["headers"])["Content-Security-Policy"]
    digest = base64.b64encode(hashlib.sha256(wake_server.SCRIPT.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in policy
    assert "connect-src 'self'" in policy
    assert "unsafe-eval" not in policy
    assert f"<script>{wake_server.SCRIPT}</script>" in cast("str", waiting["body"])
    plain = answer_event(rig.pages, event(path="/sante"))
    policy = cast("dict[str, str]", plain["headers"])["Content-Security-Policy"]
    assert "script-src" not in policy
    assert "connect-src" not in policy


def test_every_page_says_what_to_do_next() -> None:
    for status, words in (
        (Status.OVER_BUDGET, "Prévenez le porteur du projet"),
        (Status.WRONG_TYPE, "Prévenez le porteur du projet"),
        (Status.UNKNOWN, 'href="/"'),
    ):
        title, body = wake_server.REFUSED_PAGES[status]
        assert title
        assert words in body


def test_pages_load_nothing_from_elsewhere(rig: Rig) -> None:
    rig.login()
    for page_shown in (text(rig.get("/attente")), text(rig.get("/nimporte"))):
        for source in re.findall(r"url\(([^)]*)\)", page_shown):
            assert source.startswith(f"/{wake_server.FONT_FOLDER}/")
        for source in re.findall(r'src="([^"]*)"', page_shown):
            assert source.startswith("/")
        for source in re.findall(r'href="([^"]*)"', page_shown):
            assert source.startswith(("/", "https://pop.culture.gouv.fr/"))


def test_the_form_uses_the_sites_words(rig: Rig) -> None:
    page_shown = text(rig.get())
    assert "Accès réservé" in page_shown
    assert "avec le mot de passe qui leur a été remis" in page_shown
    assert "Se connecter" in page_shown
    assert "environ 5 minutes" in page_shown
    assert "Retrouver une œuvre ou un monument à partir d’une photo" in page_shown
    assert "pas un service officiel" in page_shown


def test_a_wrong_password_is_tied_to_its_field(rig: Rig) -> None:
    page_shown = text(rig.login("non"))
    assert 'aria-describedby="souci-mdp"' in page_shown
    assert 'id="souci-mdp" role="alert"' in page_shown
    assert "en-erreur" in page_shown
    assert "aria-describedby" not in text(rig.get())


def test_the_fonts_come_from_the_function_only(gallery: Rig, tmp_path: Path) -> None:
    (tmp_path / "polices").mkdir()
    for name in wake_server.FONTS:
        (tmp_path / "polices" / name).write_bytes(b"wOF2")
    page_shown = answer_event(gallery.pages, event())
    headers = cast("dict[str, str]", page_shown["headers"])
    assert "font-src 'self'" in headers["Content-Security-Policy"]
    done = answer_event(gallery.pages, event(path=f"/polices/{wake_server.FONTS[0]}"))
    served = cast("dict[str, str]", done["headers"])
    assert served["Content-Type"] == "font/woff2"
    assert served["Cache-Control"] == "public, max-age=31536000, immutable"
    assert base64.b64decode(cast("str", done["body"])) == b"wOF2"
    assert gallery.get("/polices/Spectral-Regular.woff2").status == 404
    assert gallery.get("/polices/../budget.json").status == 404


# --- the works ---------------------------------------------------------------------------------


NOTES = [
    {
        "image": "aa11",
        "title": "Les <Sirènes>",
        "by": "Un peintre",
        "place": "Saint-Omer",
        "date": "1867",
        "credit": "Base Joconde",
        "url": "https://pop.culture.gouv.fr/notice/joconde/A",
        "alt": "Ulysse et les sirènes",
    },
    {
        "image": "bb22",
        "title": "Pont du Gard",
        "by": "",
        "place": "Gard",
        "date": "",
        "credit": "Photo : quelqu’un",
        "url": "https://pop.culture.gouv.fr/notice/memoire/B",
        "alt": "Les arches",
    },
]


@pytest.fixture
def gallery(tmp_path: Path) -> Rig:
    rig = Rig()
    folder = tmp_path / "oeuvres"
    folder.mkdir()
    (folder / "aa11.jpg").write_bytes(b"\xff\xd8une image")
    rig.pages = Pages(rig.waker, PASSWORD, clock=rig.clock, art=NOTES, art_folder=folder)
    return rig


def test_the_wait_shows_one_work_and_its_notes(gallery: Rig) -> None:
    gallery.login()
    page_shown = text(gallery.get("/attente"))
    assert page_shown.count('fetchpriority="high"') == 1
    first = int(re.findall(r'data-first="(\d+)"', page_shown)[0])
    work = NOTES[first]
    assert f'src="/oeuvres/{work["image"]}.jpg"' in page_shown
    assert f'alt="{work["alt"]}"' in page_shown
    assert f'href="{work["url"]}"' in page_shown
    assert "Voir sur POP" in page_shown
    assert work["credit"] in page_shown
    assert "<Sirènes>" not in page_shown  # escaped in the page and in its data
    data = page_shown.split('id="oeuvres"')[1].split(">", 1)[1].split("</script>")[0]
    assert json.loads(data) == NOTES


def test_the_first_work_is_drawn_at_random(gallery: Rig) -> None:
    gallery.login()
    seen = {re.findall(r'data-first="(\d+)"', text(gallery.get("/attente")))[0] for _ in range(60)}
    assert seen == {"0", "1"}


def test_a_work_comes_with_a_long_cache_and_as_base64(gallery: Rig) -> None:
    done = answer_event(gallery.pages, event(path="/oeuvres/aa11.jpg"))
    headers = cast("dict[str, str]", done["headers"])
    assert headers["Content-Type"] == "image/jpeg"
    assert headers["Cache-Control"] == "public, max-age=31536000, immutable"
    assert done["isBase64Encoded"] is True
    assert base64.b64decode(cast("str", done["body"])) == b"\xff\xd8une image"


def test_a_work_is_served_without_asking_scaleway(gallery: Rig) -> None:
    def fails() -> Seen:
        raise AssertionError

    gallery.machine.look = fails
    assert gallery.get("/oeuvres/aa11.jpg").status == 200


@pytest.mark.parametrize(
    "path", ["/oeuvres/cc33.jpg", "/oeuvres/../budget.jpg", "/oeuvres/aa11.jpg/", "/oeuvres/"]
)
def test_only_the_named_works_are_served(gallery: Rig, path: str) -> None:
    assert gallery.get(path).status == 404


def test_a_work_missing_from_the_disk_is_a_404_the_page_skips(gallery: Rig) -> None:
    assert gallery.get("/oeuvres/bb22.jpg").status == 404


def test_hidden_things_stay_hidden_whatever_their_style() -> None:
    assert "[hidden]{display:none!important}" in wake_server.STYLE


def test_only_the_waiting_page_shows_images(rig: Rig) -> None:
    rig.login()
    waiting = answer_event(rig.pages, event(path="/attente"))
    assert "img-src 'self'" in cast("dict[str, str]", waiting["headers"])["Content-Security-Policy"]
    plain = answer_event(rig.pages, event(path="/sante"))
    assert "img-src" not in cast("dict[str, str]", plain["headers"])["Content-Security-Policy"]


def test_without_notes_the_wait_shows_no_gallery(rig: Rig, tmp_path: Path) -> None:
    assert wake_server.read_art(tmp_path) == []
    rig.login()
    assert 'id="oeuvres"' not in text(rig.get("/attente"))


def test_the_notes_we_ship_are_complete_and_varied() -> None:
    art = wake_server.read_art(Path(wake_server.__file__).parent)
    assert 12 <= len(art) <= 20
    assert not {"Les Sirènes", "Le Repos de Diane"} & {work["title"] for work in art}
    assert len({work["image"] for work in art}) == len(art)
    for work in art:
        assert set(work) == {"image", "title", "by", "place", "date", "credit", "url", "alt"}
        assert work["title"]
        assert work["place"]
        assert work["credit"]
        assert work["alt"]
        assert work["url"].startswith("https://pop.culture.gouv.fr/notice/")
    assert {work["url"].split("/")[4] for work in art} == {"joconde", "memoire"}


# --- passes and cookies ------------------------------------------------------------------------


def test_a_pass_is_good_until_it_expires() -> None:
    token = wake_server.make_pass(PASSWORD, 1000.0)
    assert wake_server.pass_ok(token, PASSWORD, 1000.0)
    assert not wake_server.pass_ok(token, PASSWORD, 1001.0)


def test_a_pass_needs_the_right_password() -> None:
    assert not wake_server.pass_ok(wake_server.make_pass("autre", 1000.0), PASSWORD, 0.0)


def test_a_pass_and_a_cookie_cannot_stand_in_for_each_other() -> None:
    assert not wake_server.pass_ok(wake_server.make_cookie(PASSWORD, 1000.0), PASSWORD, 0.0)
    assert not wake_server.cookie_ok(wake_server.make_pass(PASSWORD, 1000.0), PASSWORD, 0.0)


@pytest.mark.parametrize("token", [None, "", "x", ".", "1.", ".ab", "٣.ab", "1" * 5000 + ".ab"])
def test_junk_is_no_pass(token: str | None) -> None:
    assert not wake_server.pass_ok(token, PASSWORD, 0.0)


def test_a_changed_expiry_breaks_the_signature() -> None:
    _, signature = wake_server.make_pass(PASSWORD, 1000.0).split(".")
    assert not wake_server.pass_ok(f"2000.{signature}", PASSWORD, 0.0)


# --- what a new instance knows -----------------------------------------------------------------


def test_a_new_instance_shows_the_wait_of_the_last_one(rig: Rig) -> None:
    rig.login()
    rig.clock.now += 120
    rig.cold()
    assert "Attente : 2 min" in text(rig.get("/attente"))


def test_a_new_instance_still_says_there_is_no_stock(rig: Rig) -> None:
    rig.machine.stock = False
    rig.login()
    rig.clock.now += FAILURE_SHOWN_S - 1
    rig.cold()
    assert "Pas de machine disponible" in text(rig.get())
    rig.clock.now += 2
    rig.cold()
    assert 'type="password"' in text(rig.get())


def test_a_refusal_that_is_not_stock_is_not_shown_as_stock_later(rig: Rig) -> None:
    rig.machine.fail_with = RefusedError(403, "permissions_denied", "no")
    rig.login()
    rig.cold()
    assert 'type="password"' in text(rig.get())


def test_a_boot_that_failed_is_shown_after_a_new_instance_closes_it(rig: Rig) -> None:
    rig.login()
    rig.clock.now += 30
    rig.machine.stop()
    rig.clock.now += START_GRACE_S
    rig.cold()
    assert "Pas de machine disponible" in text(rig.get())


def test_a_real_session_that_nobody_came_back_to_is_closed_at_the_next_visit(rig: Rig) -> None:
    rig.login()
    start = rig.clock.now
    rig.clock.now += 3600
    rig.machine.stop()
    stopped = rig.clock.now
    rig.clock.now += 3 * 24 * 3600
    rig.cold()
    assert 'type="password"' in text(rig.get())
    assert rig.sessions()[0].end == stopped
    assert rig.sessions()[0].start == start


def test_a_wake_that_never_moved_found_days_later_is_not_shown_as_no_stock(rig: Rig) -> None:
    rig.machine.fail_with = NoAnswerError("timeout")
    rig.login()
    rig.clock.now += 3 * 24 * 3600
    rig.cold()
    assert 'type="password"' in text(rig.get())
    assert rig.sessions()[0].cancelled is True


def test_a_new_instance_counts_the_sessions_of_the_last_one_towards_the_cap(rig: Rig) -> None:
    rig.budget(spent_eur=95.0 - FULL - 1.0)
    rig.login()
    rig.machine.run()
    rig.clock.now += 2 * 3600
    rig.machine.stop()
    rig.clock.now += START_GRACE_S
    rig.cold()
    assert "Budget atteint" in text(rig.login())
    assert rig.machine.calls == 1


# --- when the store fails ----------------------------------------------------------------------


def test_a_store_that_cannot_be_read_refuses_to_wake(rig: Rig) -> None:
    rig.store.down = True
    assert "Service indisponible" in text(rig.get())
    assert "Service indisponible" in text(rig.login())
    assert rig.machine.calls == 0


def test_a_journal_that_cannot_be_written_means_no_power_on(rig: Rig) -> None:
    rig.store.read_only = True
    assert "Service indisponible" in text(rig.login())
    assert rig.machine.calls == 0


def test_a_budget_that_cannot_be_read_means_no_power_on(rig: Rig) -> None:
    read = rig.store.read

    def fails_on_the_budget(name: str) -> bytes | None:
        if name == BUDGET_FILE:
            raise StorageError("down")
        return read(name)

    rig.store.read = fails_on_the_budget
    assert "Service indisponible" in text(rig.login())
    assert rig.machine.calls == 0


def test_a_running_site_is_still_reached_when_the_store_fails(rig: Rig) -> None:
    rig.machine.run()
    rig.up = True
    rig.store.down = True
    assert rig.get().location == SITE


def test_a_refused_power_on_leaves_no_bill_even_when_its_note_is_lost(rig: Rig) -> None:
    def refuses() -> None:
        rig.store.read_only = True
        raise RefusedError(412, "out_of_stock", "no")

    rig.machine.power_on = refuses
    assert "Pas de machine disponible" in text(rig.login())
    rig.store.read_only = False
    rig.clock.now += START_GRACE_S
    rig.cold()
    rig.get()
    assert [s.cancelled for s in rig.sessions()] == [True]
    budget = read_budget(rig.store)
    assert budget is not None
    assert budget.owed(rig.sessions(), rig.clock.now) == 10.0


# --- the function's entry point ----------------------------------------------------------------


def event(
    method: str = "GET",
    path: str = "/",
    body: str = "",
    *,
    address: str = "81.1.1.1",
    encoded: bool | None = None,
) -> dict[str, object]:
    """What Scaleway hands the function (seen on a real function, 2026-11-05). A POST with a
    form comes with no `isBase64Encoded` at all."""
    shown: dict[str, object] = {
        "httpMethod": method,
        "path": path,
        "body": body,
        "headers": {"X-Real-Ip": address, "X-Forwarded-For": f"9.9.9.9,{address}, 100.96.2.56"},
        "queryStringParameters": {},
    }
    if encoded is not None:
        shown["isBase64Encoded"] = encoded
    return shown


def test_a_form_reaches_the_page_as_scaleway_sends_it(rig: Rig) -> None:
    done = answer_event(rig.pages, event("POST", body=f"password={PASSWORD}"))
    assert done["statusCode"] == 303
    headers = cast("dict[str, str]", done["headers"])
    assert headers["Location"] == "/attente"
    assert headers["Set-Cookie"].startswith(f"{wake_server.COOKIE}=")


def test_the_cookie_comes_back_through_scaleways_headers_in_any_case(rig: Rig) -> None:
    cookie = rig.cookie()
    rig.machine.run()
    rig.up = True
    for name in ("Cookie", "cookie"):
        back = event(path="/entrer")
        cast("dict[str, str]", back["headers"])[name] = cookie
        done = answer_event(rig.pages, back)
        pass_in(cast("dict[str, str]", done["headers"])["Location"])


def test_the_state_comes_back_as_json_through_the_function(rig: Rig) -> None:
    rig.login()
    done = answer_event(rig.pages, event(path="/etat"))
    assert cast("dict[str, str]", done["headers"])["Content-Type"] == "application/json"
    assert json.loads(cast("str", done["body"]))["stage"] == "machine"


def test_a_form_in_base64_reaches_the_page_too(rig: Rig) -> None:
    body = base64.b64encode(f"password={PASSWORD}".encode()).decode()
    done = answer_event(rig.pages, event("POST", body=body, encoded=True))
    assert done["statusCode"] == 303
    assert rig.machine.calls == 1


def test_neither_the_password_nor_the_key_reaches_the_log(
    rig: Rig, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    answer_event(rig.pages, event("POST", body=f"password={PASSWORD}"))
    answer_event(rig.pages, event("POST", body="password=mauvais-essai"))
    assert PASSWORD not in caplog.text
    assert "mauvais-essai" not in caplog.text
    assert "POST / 303" in caplog.text


def test_the_answers_forbid_scripts_and_framing(rig: Rig) -> None:
    done = answer_event(rig.pages, event())
    headers = cast("dict[str, str]", done["headers"])
    assert headers["Content-Security-Policy"].startswith("default-src 'none'")
    assert headers["Cache-Control"] == "no-store"
    assert headers["Referrer-Policy"] == "no-referrer"
    assert headers["Content-Type"] == "text/html; charset=utf-8"
    assert "Accès réservé" in cast("str", done["body"])


def test_the_limit_counts_the_address_scaleway_names_not_the_one_the_visitor_claims(
    rig: Rig,
) -> None:
    for n in range(ATTEMPTS_PER_ADDRESS):
        one = event("POST", body="password=non")
        cast("dict[str, str]", one["headers"])["X-Forwarded-For"] = f"6.6.6.{n}, 100.96.2.56"
        assert answer_event(rig.pages, one)["statusCode"] == 403
    assert answer_event(rig.pages, event("POST", body="password=non"))["statusCode"] == 429
    other = event("POST", body="password=non", address="81.1.1.2")
    assert answer_event(rig.pages, other)["statusCode"] == 403


def test_a_header_in_lower_case_is_read_too(rig: Rig) -> None:
    for _ in range(ATTEMPTS_PER_ADDRESS):
        one = event("POST", body="password=non")
        one["headers"] = {"x-real-ip": "81.1.1.1"}
        answer_event(rig.pages, one)
    assert answer_event(rig.pages, event("POST", body="password=non"))["statusCode"] == 429


def test_a_big_body_is_refused(rig: Rig) -> None:
    big = event("POST", body=f"password={'x' * MAX_BODY_BYTES}")
    assert answer_event(rig.pages, big)["statusCode"] == 413
    assert rig.machine.calls == 0


def test_the_health_page_asks_nothing_of_anyone(rig: Rig) -> None:
    rig.store.down = True

    def fails() -> Seen:
        raise AssertionError

    rig.machine.look = fails
    done = answer_event(rig.pages, event(path="/sante"))
    assert (done["statusCode"], done["body"]) == (200, "ok")


ENVIRONMENT = {
    "WAKE_PASSWORD": PASSWORD,
    "WAKE_ACCESS_KEY": "SCWACCESS",
    "WAKE_SECRET_KEY": "clef",
    "WAKE_SERVER_ID": "s1",
    "WAKE_ZONE": "fr-par-2",
    "WAKE_SITE_URL": SITE,
    "WAKE_TYPE": "L4-1-24G",
    "WAKE_REGION": "fr-par",
    "WAKE_BUCKET": "miroir-wake",
}


def test_the_pages_are_built_from_the_environment() -> None:
    pages = pages_from(ENVIRONMENT)
    assert pages.waker.target == TARGET


@pytest.mark.parametrize("missing", ["WAKE_PASSWORD", "WAKE_SECRET_KEY", "WAKE_BUCKET"])
def test_a_missing_value_stops_the_page_from_starting(missing: str) -> None:
    with pytest.raises(KeyError):
        pages_from({k: v for k, v in ENVIRONMENT.items() if k != missing})


def test_an_empty_password_never_opens_the_page() -> None:
    with pytest.raises(ValueError, match="password"):
        pages_from({**ENVIRONMENT, "WAKE_PASSWORD": ""})


def test_handle_keeps_one_limiter_while_the_instance_lives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[object] = []

    def counted(environment: object) -> str:
        built.append(environment)
        return "the pages"

    monkeypatch.setattr(wake_server, "pages_from", counted)
    monkeypatch.setattr(wake_server, "answer_event", lambda pages, _: {"pages": pages})
    wake_server.live_pages.cache_clear()
    assert wake_server.handle({}, None) == {"pages": "the pages"}
    assert wake_server.handle({}, None) == {"pages": "the pages"}
    assert len(built) == 1
    wake_server.live_pages.cache_clear()


def test_the_limiter_forgets_a_full_window() -> None:
    clock = Clock()
    attempts = Attempts(clock)
    for _ in range(ATTEMPTS_PER_ADDRESS):
        assert attempts.allow("a")
    assert not attempts.allow("a")
    clock.now += 60
    assert attempts.allow("a")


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
