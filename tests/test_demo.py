"""The demo machine (`miroir.jobs.demo`): power, money, the idle watcher, what goes to the
machine, and the site's visit mark. A fake API in memory; no network, no SSH."""

# ruff: noqa: ARG002 (the fake takes the API's arguments and ignores the zone)

from __future__ import annotations

import io
import json
import logging
import os
import random
import zipfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image as PILImage
from pydantic import SecretStr
from typer.testing import CliRunner

from miroir.cli import demo as cli_demo
from miroir.config import Settings
from miroir.jobs import demo as demo_module
from miroir.jobs import scaleway
from miroir.jobs import wake as wake_jobs
from miroir.jobs.demo import (
    DEMO_OFFER,
    Demo,
    DemoMachine,
    DemoState,
    StoredWake,
    WakeLink,
    WakeUnreachableError,
    WatchRule,
    caddyfile,
    container_commands,
    create_demo,
    find_demo,
    find_wake,
    has_gpu,
    hostname,
    minutes_since_visit,
    pull_chat_logs,
    read_idle_minutes,
    read_state,
    rest_eur_per_hour,
    should_power_off,
    site_env,
    wake_eur_per_hour,
    watch_idle,
    write_state,
)
from miroir.jobs.scaleway import (
    JSON,
    InstanceApi,
    Leftover,
    MachineLedger,
    ScalewayError,
    delete_leftovers,
    leftovers,
)
from miroir.jobs.scw_run import Shell
from miroir.jobs.wake import (
    FunctionsApi,
    art_names,
    deploy_wake,
    function_spec,
    prepare_art,
    remove_wake,
    remove_wake_machine,
    small_jpeg,
    wake_zip,
)
from miroir.jobs.wake_server import FONTS, Budget, Journal, Seen, Session, Target, Waker
from miroir.web.app import create_app
from miroir.web.fake import LocalBackend
from miroir.web.visits import VisitMark, last_visit
from tests import web_helpers as h
from tests.helpers import FIXTURE_EXPORTS, MemoryStore

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client

PASSWORD = "test-mot-de-passe"
HOUR = 3600.0


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    values = {
        "scw_access_key": SecretStr("SCWTESTACCESS"),
        "scw_secret_key": SecretStr("test-secret"),
        "scw_project_id": "project",
        "scw_budget_eur": 50.0,
        "app_password": SecretStr(PASSWORD),
        "openrouter_api_key": SecretStr("sk-or-test"),
        "mistral_api_key": None,
    }
    base = Settings(data_dir=tmp_path / "data", exports_dir=FIXTURE_EXPORTS)
    settings = base.model_copy(update=values)
    settings.demo_dir.mkdir(parents=True)
    (settings.demo_dir / "id_ed25519").write_text("private")
    (settings.demo_dir / "id_ed25519.pub").write_text("ssh-ed25519 AAAA demo\n")
    return settings


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeApi:
    """One zone's servers and IPs in memory."""

    def __init__(self) -> None:
        self.free = {"L4-1-24G"}
        """Commercial types that can power on."""
        self.by_id: dict[str, JSON] = {}
        self.reserved: list[JSON] = []
        self.actions: list[tuple[str, str]] = []
        self.made_with_ip: str | None = None
        self.made_on: scaleway.Offer | None = None

    def create_ip(self, zone: str, tags: list[str]) -> JSON:
        number = len(self.reserved) + 1
        ip: JSON = {"id": f"ip{number}", "address": "51.15.1.2", "tags": tags, "server": None}
        self.reserved.append(ip)
        return ip

    def create_server(
        self, offer: scaleway.Offer, name: str, tags: list[str], *, ip_id: str | None = None
    ) -> JSON:
        self.made_with_ip = ip_id
        self.made_on = offer
        server_id = "s1" if name == "miroir-demo" else "w1"
        server: JSON = {
            "id": server_id,
            "name": name,
            "state": "stopped",
            "tags": tags,
            "commercial_type": offer.commercial_type,
            "public_ips": [{"id": ip_id, "address": "51.15.1.2", "family": "inet"}],
            "modification_date": "2026-11-03T10:00:00+00:00",
            "volumes": {"0": {"id": "v1", "volume_type": "sbs_volume"}},
        }
        self.by_id[server_id] = server
        return server

    def delete_server(self, zone: str, server_id: str) -> None:
        del self.by_id[server_id]

    def delete_ip(self, zone: str, ip_id: str) -> None:
        self.reserved = [ip for ip in self.reserved if ip["id"] != ip_id]

    def delete_block_volume(self, zone: str, volume_id: str) -> None:
        pass

    def set_user_data(self, zone: str, server_id: str, key: str, text: str) -> None:
        assert "ssh-ed25519" in text

    def set_type(self, zone: str, server_id: str, commercial_type: str) -> None:
        assert self.by_id[server_id]["state"] == "stopped"
        self.by_id[server_id]["commercial_type"] = commercial_type

    def set_tags(self, zone: str, server_id: str, tags: list[str]) -> None:
        self.by_id[server_id]["tags"] = tags

    def action(self, zone: str, server_id: str, action: str) -> None:
        self.actions.append((server_id, action))
        if action == "poweron":
            if self.by_id[server_id]["commercial_type"] not in self.free:
                raise ScalewayError(412, "out_of_stock", "out of stock")
            self.by_id[server_id]["state"] = "running"
        elif action == "poweroff":
            self.by_id[server_id]["state"] = "stopped"
        elif action == "terminate":
            del self.by_id[server_id]

    def server(self, zone: str, server_id: str) -> JSON | None:
        return self.by_id.get(server_id)

    def servers(self, zone: str) -> list[JSON]:
        return list(self.by_id.values())

    def block_volumes(self, zone: str) -> list[JSON]:
        return [{"id": "v1", "references": [{"id": "s1"}], "size": 100 * 10**9}]

    def instance_volumes(self, zone: str) -> list[JSON]:
        return []

    def ips(self, zone: str) -> list[JSON]:
        return [{**ip, "server": {"id": "s1"}} for ip in self.reserved]


def _api(fake: FakeApi) -> InstanceApi:
    return cast("InstanceApi", fake)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scaleway, "POLL_S", 0.0)
    monkeypatch.setattr(demo_module, "POLL_S", 0.0)


def made(settings: Settings, fake: FakeApi, clock: Clock) -> tuple[Demo, DemoMachine]:
    demo = Demo(settings, _api(fake), clock)
    machine = create_demo(demo, "ssh-ed25519 AAAA test")
    return demo, machine


def ledger(settings: Settings) -> list[dict[str, object]]:
    path = settings.scaleway_dir / "spend.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


# --- making it ---------------------------------------------------------------------------------


def test_create_reserves_a_flexible_ip_and_tags_the_machine_as_the_demo(
    settings: Settings,
) -> None:
    fake = FakeApi()
    _, machine = made(settings, fake, Clock())
    assert fake.made_with_ip == "ip1"
    assert machine.state == "running"
    assert machine.url == "https://51-15-1-2.sslip.io"
    tags = set(cast("list[str]", fake.by_id["s1"]["tags"]))
    assert tags == {"miroir", "miroir-demo", "AUTHORIZED_KEY=ssh-ed25519_AAAA_test"}
    found = find_demo(_api(fake))
    assert found is not None
    assert found.server_id == "s1"


def test_cleanup_lists_the_demo_machine_but_never_deletes_it(settings: Settings) -> None:
    fake = FakeApi()
    made(settings, fake, Clock())
    found = leftovers(_api(fake), ("fr-par-2",))
    assert [f.kind for f in found] == ["demo"]  # its volume and IP are attached: not loose
    delete_leftovers(_api(fake), [Leftover("fr-par-2", "demo", "s1", "miroir-demo")])
    assert "s1" in fake.by_id
    assert ("s1", "terminate") not in fake.actions


# --- power and money ---------------------------------------------------------------------------


def test_a_session_goes_to_the_ledger_when_powered_off(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    clock.now += 90 * 60
    demo.power_off(machine)
    lines = ledger(settings)
    session = next(line for line in lines if line["purpose"] == "demo")
    assert session["minutes"] == 90
    assert session["cost_eur"] == pytest.approx(1.5 * DEMO_OFFER.eur_per_hour, abs=1e-3)
    storage = next(line for line in lines if line["purpose"] == "demo storage")
    assert storage["cost_eur"] == pytest.approx(1.5 * rest_eur_per_hour(), abs=1e-4)
    assert read_state(demo.state_path).session_start is None


def test_a_machine_that_powered_itself_off_is_billed_until_it_stopped(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, _ = made(settings, fake, clock)
    session_start = read_state(demo.state_path).session_start
    assert session_start is not None
    # The watcher powered it off 70 minutes in; the Mac looks a day later.
    fake.by_id["s1"]["state"] = "stopped"
    stopped = session_start + 70 * 60
    fake.by_id["s1"]["modification_date"] = _iso(stopped)
    clock.now += 24 * HOUR
    found = find_demo(_api(fake))
    assert found is not None
    demo.settle(found)
    session = next(line for line in ledger(settings) if line["purpose"] == "demo")
    assert session["minutes"] == 70


def test_the_month_at_rest_counts_the_crop_volume(settings: Settings) -> None:
    demo = Demo(settings, _api(FakeApi()), Clock())
    assert demo.month_at_rest(DemoState()) == pytest.approx(13.14, abs=0.01)
    assert demo.month_at_rest(DemoState(extra_gb=200)) == pytest.approx(32.12, abs=0.01)


def test_power_on_adds_the_key_tag_the_boot_needs(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    machine = demo.power_off(machine)
    fake.by_id["s1"]["tags"] = ["miroir", "miroir-demo"]  # made before the tag existed
    demo.power_on(machine)
    assert "AUTHORIZED_KEY=ssh-ed25519_AAAA_demo" in cast("list[str]", fake.by_id["s1"]["tags"])


def test_power_on_is_refused_past_the_cap(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    machine = demo.power_off(machine)
    MachineLedger(settings.scaleway_dir / "spend.jsonl").record_cost(
        "earlier", "fr-par-2", "L40S", minutes=1, cost=46.0, purpose="embed"
    )
    with pytest.raises(RuntimeError, match="Scaleway cap"):
        demo.power_on(machine)
    assert fake.by_id["s1"]["state"] == "stopped"


def test_without_a_free_l4_it_runs_on_the_cpu_and_is_billed_at_that_price(
    settings: Settings,
) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    machine = demo.power_off(machine)
    fake.free = {"POP2-HM-12C-96G"}  # no L4, no L40S
    machine = demo.power_on(machine)
    assert machine.commercial_type == "POP2-HM-12C-96G"
    assert not has_gpu(machine.commercial_type)
    clock.now += HOUR
    demo.power_off(machine)
    session = [line for line in ledger(settings) if line["purpose"] == "demo"][-1]
    assert session["type"] == "POP2-HM-12C-96G"
    assert session["cost_eur"] == pytest.approx(0.62, abs=1e-3)


def test_the_next_up_goes_back_to_an_l4_when_one_is_free(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    machine = demo.power_off(machine)
    fake.by_id["s1"]["commercial_type"] = "POP2-HM-12C-96G"
    found = find_demo(_api(fake))
    assert found is not None
    assert demo.power_on(found).commercial_type == "L4-1-24G"


def test_a_type_can_be_asked_for(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    machine = demo.power_off(machine)
    fake.free = {"L4-1-24G", "POP2-HM-12C-96G"}
    assert demo.power_on(machine, only="POP2-HM-12C-96G").commercial_type == "POP2-HM-12C-96G"


def test_gpu_only_waits_then_says_none_was_free(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    machine = demo.power_off(machine)
    fake.free = {"POP2-HM-12C-96G"}
    waits: list[float] = []
    demo = Demo(settings, _api(fake), clock, sleep=waits.append)
    with pytest.raises(RuntimeError, match="none of L4-1-24G, L40S-1-48G free"):
        demo.power_on(machine, allow_cpu=False)
    assert len(waits) == demo_module.STOCK_TRIES - 1


def test_a_gpu_freed_while_waiting_starts_the_machine(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    machine = demo.power_off(machine)
    fake.free = set()

    def wait(_: float) -> None:
        fake.free = {"L4-1-24G"}

    demo = Demo(settings, _api(fake), clock, sleep=wait)
    assert demo.power_on(machine, allow_cpu=False).state == "running"


def test_a_type_past_the_cap_is_left_out(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    machine = demo.power_off(machine)
    MachineLedger(settings.scaleway_dir / "spend.jsonl").record_cost(
        "earlier", "fr-par-2", "L4", minutes=1, cost=40.0, purpose="embed"
    )  # €50 cap: 8 h of an L40S (€11.76) no longer fits, 8 h of an L4 (€6.32) does
    fake.free = {"L40S-1-48G"}
    with pytest.raises(RuntimeError, match="none of L4-1-24G, POP2"):
        Demo(settings, _api(fake), clock, sleep=lambda _: None).power_on(machine)


def test_containers_for_a_machine_without_gpu_ask_for_none(settings: Settings) -> None:
    machine = DemoMachine("s1", "fr-par-2", "running", "51.15.1.2", None, "POP2-HM-12C-96G")
    assert "--gpus" not in " ".join(container_commands(machine, settings, gpu=False))
    assert "--gpus all" in " ".join(container_commands(machine, settings, gpu=True))


def test_status_counts_the_open_session(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    clock.now += 30 * 60 + 1
    state = demo.settle(machine)
    assert demo.session_cost(state) == pytest.approx(31 * 60 * DEMO_OFFER.eur_per_s)


# --- the watcher -------------------------------------------------------------------------------


RULE = WatchRule(idle_s=HOUR, max_s=8 * HOUR)


@pytest.mark.parametrize(
    ("now", "visit", "why"),
    [
        (30 * 60, None, None),  # booted half an hour ago, nobody yet
        (61 * 60, None, "no visitor for 60 min"),
        (2 * HOUR, 1.5 * HOUR, None),  # a visitor half an hour ago
        (2 * HOUR, -5 * HOUR, "no visitor for 60 min"),  # a visit from an earlier session
        (8 * HOUR, 8 * HOUR - 60, "on for 8 h"),
    ],
)
def test_the_watcher_powers_off_when_idle_or_on_too_long(
    now: float, visit: float | None, why: str | None
) -> None:
    assert should_power_off(RULE, now=now, booted=0.0, last_visit=visit) == why


def test_the_watcher_calls_power_off_and_reads_the_sessions_idle_limit(
    settings: Settings, tmp_path: Path
) -> None:
    fake, clock = FakeApi(), Clock(0.0)
    made(settings, fake, Clock())
    state = tmp_path / "state"
    state.mkdir()
    (state / "idle-minutes").write_text("5\n")

    def sleep(seconds: float) -> None:
        clock.now += seconds

    why = watch_idle(
        settings,
        server_id="s1",
        zone="fr-par-2",
        state=state,
        idle_minutes=60,
        max_hours=8,
        clock=clock,
        sleep=sleep,
        booted=0.0,
        api=_api(fake),
    )
    assert why == "no visitor for 5 min"
    assert clock.now == 5 * 60
    assert fake.actions[-1] == ("s1", "poweroff")


def test_an_idle_limit_from_an_earlier_boot_is_ignored(tmp_path: Path) -> None:
    # `demo up --idle-minutes 5` once; a later boot with no Mac must get the default back.
    path = tmp_path / "idle-minutes"
    path.write_text("5\n")
    os.utime(path, (1000.0, 1000.0))
    assert read_idle_minutes(path, 60, booted=2000.0) == 60
    assert read_idle_minutes(path, 60, booted=500.0) == 5


# --- what goes to the machine ------------------------------------------------------------------


def test_secrets_go_only_into_the_site_env_file(settings: Settings) -> None:
    machine = DemoMachine("s1", "fr-par-2", "running", "51.15.1.2", None)
    env = site_env(settings)
    assert f"APP_PASSWORD={PASSWORD}\n" in env
    assert "OPENROUTER_API_KEY=sk-or-test\n" in env
    assert "MISTRAL_API_KEY" not in env
    assert "SCW_SECRET_KEY" not in env  # the site never holds the Scaleway key
    commands = " ".join(container_commands(machine, settings))
    for secret in (PASSWORD, "sk-or-test", "test-secret"):
        assert secret not in commands
    assert "--env-file /opt/miroir/site.env" in commands
    assert "--network host" in commands


def test_caddy_serves_the_sslip_name_and_streams_the_conversation() -> None:
    text = caddyfile("51.15.1.2")
    assert text.startswith(f"{hostname('51.15.1.2')} {{")
    assert "reverse_proxy 127.0.0.1:8000" in text
    assert "flush_interval -1" in text


# --- the site's visit mark ---------------------------------------------------------------------


def test_the_visit_mark_is_touched_at_most_every_30_seconds(tmp_path: Path) -> None:
    clock = Clock(0.0)
    mark = VisitMark(tmp_path / "last-visit", clock=clock)
    assert last_visit(mark.path) is None
    mark.touch()
    os.utime(mark.path, (1.0, 1.0))
    clock.now = 10.0
    mark.touch()  # too soon: untouched
    assert last_visit(mark.path) == 1.0
    clock.now = 31.0
    mark.touch()
    assert last_visit(mark.path) != 1.0


def test_only_requests_with_a_session_count_as_visits(tmp_path: Path) -> None:
    visits: list[int] = []
    engine, _ = h.engine(building=False)
    (tmp_path / "index.html").write_text("<p>Miroir</p>")
    app = create_app(
        ui_dir=tmp_path,
        catalog=engine.catalog,
        backend=LocalBackend(engine),
        password=PASSWORD,
        session_key=b"k" * 32,
        secure_cookies=False,
        on_visit=lambda: visits.append(1),
    )
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/me").status_code == 401
    assert not visits
    assert client.post("/api/login", json={"password": PASSWORD}).status_code == 200
    assert client.get("/api/me").status_code == 200
    assert visits == [1]


def _iso(when: float) -> str:
    from datetime import UTC, datetime  # noqa: PLC0415

    return datetime.fromtimestamp(when, UTC).isoformat()


def test_tool_search_gathers_its_filter_facts_ahead() -> None:
    from miroir.web.toolsearch import ToolSearch  # noqa: PLC0415

    engine, _ = h.engine(building=False)
    tools = ToolSearch(engine)
    tools.warm()
    facts = tools._facts
    assert facts is not None
    assert len(facts.bases) == engine.catalog.entity_count


class LogShell:
    """Answers `find` with two log files and `cat` with their text; `stat` with a time."""

    def __init__(self, visited: str) -> None:
        self.visited = visited

    def run(self, command: str, **_: object) -> str:
        if command.startswith("cd "):
            return "./2026-11-04/abc.jsonl\n./2026-11-04/def.jsonl\n"
        if command.startswith("stat "):
            return self.visited
        return '{"turn": 1}\n'


def test_chat_logs_come_back_once(settings: Settings) -> None:
    shell = cast("Shell", LogShell(""))
    written, target = pull_chat_logs(settings, shell)
    assert target == settings.chat_logs_dir / "hosted"
    assert sorted(p.name for p in written) == ["abc.jsonl", "def.jsonl"]
    assert pull_chat_logs(settings, shell)[0] == []


def test_the_last_visit_is_none_until_someone_comes() -> None:
    assert minutes_since_visit(cast("Shell", LogShell(""))) is None
    seen = minutes_since_visit(cast("Shell", LogShell("0")))
    assert seen is not None
    assert seen > 0


# --- sessions the wake page started ------------------------------------------------------------


class FakeWake:
    """The wake page's journal and last budget."""

    def __init__(self, sessions: list[Session] | None = None) -> None:
        self.journal = sessions or []
        self.budgets: list[Budget] = []
        self.reachable = True

    def sessions(self) -> list[Session]:
        if not self.reachable:
            raise WakeUnreachableError("no answer")
        return list(self.journal)

    def send_budget(self, budget: Budget) -> None:
        if not self.reachable:
            raise WakeUnreachableError("no answer")
        self.budgets.append(budget)


WAKE_URL = "https://miroirwake-miroir-wake.functions.fnc.fr-par.scw.cloud"


def with_wake(settings: Settings, fake: FakeApi, clock: Clock, wake: WakeLink) -> Demo:
    """A demo machine, off and settled, and a wake function that has just been deployed."""
    demo, machine = made(settings, fake, clock)
    demo.power_off(machine)
    write_state(demo.state_path, replace(read_state(demo.state_path), wake_url=WAKE_URL))
    return replace(demo, wake_link=lambda _: wake)


def with_old_machine(settings: Settings, fake: FakeApi, clock: Clock) -> Demo:
    """A demo machine, off and settled, and the machine that held the wake page before."""
    demo, machine = made(settings, fake, clock)
    demo.power_off(machine)
    fake.by_id["w1"] = {
        "id": "w1",
        "name": "miroir-wake",
        "state": "running",
        "tags": ["miroir", "miroir-wake"],
        "commercial_type": "STARDUST1-S",
        "public_ips": [{"id": "ip2", "address": "151.115.1.2", "family": "inet"}],
    }
    state = read_state(demo.state_path)
    write_state(demo.state_path, replace(state, wake_type="STARDUST1-S", wake_paid_until=clock.now))
    return demo


def seen(fake: FakeApi) -> DemoMachine:
    found = find_demo(_api(fake))
    assert found is not None
    return found


def stop_at(fake: FakeApi, when: float) -> None:
    fake.by_id["s1"]["state"] = "stopped"
    fake.by_id["s1"]["modification_date"] = _iso(when)


def wake_lines(settings: Settings) -> list[dict[str, object]]:
    return [line for line in ledger(settings) if "wake-" in str(line["name"])]


def demo_minutes(settings: Settings) -> list[object]:
    return [line["minutes"] for line in ledger(settings) if line["purpose"] == "demo"]


def test_a_finished_wake_session_is_billed_once(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    start = clock.now + HOUR
    wake.journal = [Session(start, "L4-1-24G", end=start + 90 * 60)]
    clock.now += 5 * HOUR
    demo.settle(seen(fake))
    lines = wake_lines(settings)
    assert len(lines) == 1
    assert lines[0]["minutes"] == 90
    assert lines[0]["cost_eur"] == pytest.approx(1.5 * 0.79, abs=1e-3)
    assert lines[0]["type"] == "L4-1-24G"
    clock.now += HOUR
    demo.settle(seen(fake))
    assert len(wake_lines(settings)) == 1
    assert read_state(demo.state_path).session_start is None


def test_a_running_wake_session_is_not_taken_for_one_from_the_console(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    before = len(demo_minutes(settings))
    start = clock.now + 60
    wake.journal = [Session(start, "L4-1-24G")]
    fake.by_id["s1"]["state"] = "running"
    clock.now += 20 * 60
    state = demo.settle(seen(fake))
    assert state.session_start is None
    assert state.wake_open == start
    assert demo.session_cost(state) == pytest.approx(19 * 0.79 / 60, abs=1e-3)
    assert wake_lines(settings) == []
    # The Mac sees it stop before the wake page writes its end.
    stop_at(fake, clock.now + 40 * 60)
    clock.now += 41 * 60
    state = demo.settle(seen(fake))
    assert state.wake_open is None
    assert [line["minutes"] for line in wake_lines(settings)] == [59]
    assert len(demo_minutes(settings)) == before + 1


def test_a_wake_of_a_moment_ago_is_left_alone_while_scaleway_says_stopped(
    settings: Settings,
) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    wake.journal = [Session(clock.now - 5, "L4-1-24G")]
    state = demo.settle(seen(fake))
    assert wake_lines(settings) == []
    assert state.wake_open is not None


def test_a_wake_that_never_started_the_machine_is_not_billed(settings: Settings) -> None:
    # Nobody came back to the page to close it, and Scaleway's last change is before the start.
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    stop_at(fake, clock.now - HOUR)
    wake.journal = [Session(clock.now, "L4-1-24G")]
    clock.now += HOUR
    state = demo.settle(seen(fake))
    assert wake_lines(settings) == []
    assert state.wake_open is None


def test_several_wake_sessions_while_the_mac_is_away(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    base = clock.now
    wake.journal = [
        Session(base + HOUR, "L4-1-24G", end=base + 2 * HOUR),
        Session(base + 3 * HOUR, "L4-1-24G", cancelled=True),
        Session(base + 4 * HOUR, "L4-1-24G", end=base + 4.5 * HOUR),
    ]
    clock.now += 24 * HOUR
    demo.settle(seen(fake))
    assert [line["minutes"] for line in wake_lines(settings)] == [60, 30]


def test_a_mac_session_ends_at_the_stop_before_the_next_wake(settings: Settings) -> None:
    # `demo up`, the watcher stops it, a visitor wakes it: the Mac looks only afterwards. Without
    # the wake's note, the Mac session would run up to the visitor's stop and bill it twice.
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    started = clock.now
    demo.power_on(seen(fake))
    before = len(demo_minutes(settings))
    stopped = started + 70 * 60
    woken = started + 5 * HOUR
    wake.journal = [Session(woken, "L4-1-24G", before_stop=stopped)]
    fake.by_id["s1"]["state"] = "running"
    clock.now = woken + HOUR
    state = demo.settle(seen(fake))
    assert state.session_start is None
    assert state.wake_open == woken
    assert demo_minutes(settings)[before:] == [70]
    stop_at(fake, woken + 2 * HOUR)
    clock.now = woken + 3 * HOUR
    demo.settle(seen(fake))
    assert demo_minutes(settings)[before:] == [70, 120]


def test_with_no_journal_no_session_moves_and_none_is_lost(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    before = len(demo_minutes(settings))
    start = clock.now + 60
    wake.journal = [Session(start, "L4-1-24G")]
    wake.reachable = False
    fake.by_id["s1"]["state"] = "running"
    clock.now += HOUR
    state = demo.settle(seen(fake))
    assert state.session_start is None  # not taken for a console session
    assert len(demo_minutes(settings)) == before
    stop_at(fake, start + HOUR)
    clock.now += 2 * HOUR
    wake.reachable = True
    demo.settle(seen(fake))
    assert demo_minutes(settings)[before:] == [60]


def test_storage_is_still_billed_when_the_journal_cannot_be_read(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    wake.reachable = False
    clock.now += HOUR
    assert demo.settle(seen(fake)).rest_paid_until == clock.now


def test_up_is_refused_when_the_journal_cannot_be_read(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    wake.reachable = False
    with pytest.raises(RuntimeError, match="the cap cannot be checked"):
        demo.power_on(seen(fake))
    assert fake.by_id["s1"]["state"] == "stopped"


def test_up_counts_the_wake_sessions_before_it_checks_the_cap(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    spent = MachineLedger(settings.scaleway_dir / "spend.jsonl").total_eur()
    room = settings.scw_budget_eur - spent - 8 * DEMO_OFFER.eur_per_hour
    hours = (room + 1) / DEMO_OFFER.eur_per_hour
    wake.journal = [Session(clock.now, "L4-1-24G", end=clock.now + hours * HOUR)]
    clock.now += hours * HOUR + 60
    with pytest.raises(RuntimeError, match="Scaleway cap"):
        demo.power_on(seen(fake), allow_cpu=False, only="L4-1-24G")


def test_what_the_wake_page_counts_does_not_change_when_the_mac_bills(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    demo.settle(seen(fake))
    first = wake.budgets[-1]
    start = clock.now + HOUR
    wake.journal = [Session(start, "L4-1-24G", end=start + HOUR)]
    clock.now = start + 2 * HOUR
    owed_before = first.owed(wake.journal, clock.now)
    demo.settle(seen(fake))
    second = wake.budgets[-1]
    assert second.billed_through == start
    assert second.spent_eur == pytest.approx(owed_before, abs=0.01)
    assert second.owed(wake.journal, clock.now) == pytest.approx(owed_before, abs=0.01)
    assert second.owed(wake.journal, clock.now) == pytest.approx(demo.ledger.total_eur(), abs=1e-6)


def test_the_budget_stops_at_the_first_session_not_billed(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    base = clock.now
    wake.journal = [
        Session(base + 60, "L4-1-24G", end=base + 120),
        Session(base + 3 * HOUR, "L4-1-24G"),
    ]
    fake.by_id["s1"]["state"] = "running"
    clock.now += 4 * HOUR
    demo.settle(seen(fake))
    assert wake.budgets[-1].billed_through == base + 60


def test_a_session_running_from_the_mac_counts_at_its_longest(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    demo.power_on(seen(fake))
    total = demo.ledger.total_eur()
    assert wake.budgets[-1].spent_eur == pytest.approx(total + 8 * DEMO_OFFER.eur_per_hour)


def test_the_wake_page_keeps_its_last_budget_when_it_cannot_be_told(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)

    def refuses(budget: Budget) -> None:
        raise WakeUnreachableError(f"no answer to {budget.spent_eur}")

    wake.send_budget = refuses
    demo.settle(seen(fake))  # no error
    assert demo.power_off(seen(fake)).state == "stopped"


def test_the_wake_machine_goes_to_the_ledger_like_the_storage(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo = with_old_machine(settings, fake, clock)
    clock.now += 10 * HOUR
    demo.settle(seen(fake))
    line = next(line for line in ledger(settings) if line["purpose"] == "wake machine")
    assert line["name"] == "miroir-wake"
    assert line["zone"] == "pl-waw-2"
    assert line["cost_eur"] == pytest.approx(10 * wake_eur_per_hour("STARDUST1-S"), abs=1e-3)
    clock.now += HOUR
    demo.settle(seen(fake))
    lines = [line for line in ledger(settings) if line["purpose"] == "wake machine"]
    assert [line["minutes"] for line in lines] == [600, 60]


def test_a_wake_machine_deleted_in_the_console_stops_being_billed(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo = with_old_machine(settings, fake, clock)
    del fake.by_id["w1"]
    clock.now += HOUR
    assert demo.settle(seen(fake)).wake_type is None
    clock.now += HOUR
    demo.settle(seen(fake))
    assert len([line for line in ledger(settings) if line["purpose"] == "wake machine"]) == 1


def test_the_month_at_rest_counts_the_wake_machine(settings: Settings) -> None:
    demo = Demo(settings, _api(FakeApi()), Clock())
    state = DemoState(extra_gb=200, wake_type="STARDUST1-S")
    assert demo.month_at_rest(state) == pytest.approx(36.57, abs=0.01)
    assert wake_eur_per_hour("DEV1-S") > wake_eur_per_hour("STARDUST1-S")


def test_the_wake_machine_is_never_taken_for_the_demo_machine(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    with_old_machine(settings, fake, clock)
    del fake.by_id["s1"]
    assert find_demo(_api(fake)) is None
    wake = find_wake(_api(fake))
    assert wake is not None
    assert wake.server_id == "w1"


def test_cleanup_lists_the_wake_machine_but_never_deletes_it(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    with_old_machine(settings, fake, clock)
    found = leftovers(_api(fake), ("pl-waw-2",))
    assert sorted(f.kind for f in found) == ["demo", "wake"]
    delete_leftovers(_api(fake), found)
    assert "w1" in fake.by_id
    assert ("w1", "terminate") not in fake.actions


class SharedMachine:
    """The wake page's view of the demo machine in `FakeApi`."""

    def __init__(self, fake: FakeApi, clock: Clock) -> None:
        self.fake = fake
        self.clock = clock

    def look(self) -> Seen:
        server = self.fake.by_id["s1"]
        changed = datetime.fromisoformat(str(server["modification_date"])).timestamp()
        return Seen(str(server["state"]), changed, str(server["commercial_type"]))

    def power_on(self) -> None:
        self.fake.by_id["s1"]["state"] = "running"
        self.fake.by_id["s1"]["modification_date"] = _iso(self.clock.now)


@pytest.mark.parametrize("seed", range(40))
def test_every_session_is_billed_once_whoever_started_it_and_whenever_the_mac_looks(
    settings: Settings, seed: int
) -> None:
    """Sessions from the Mac and the page, in any order, with the Mac and a visitor looking at
    any time, and maybe nobody: the ledger holds each real session exactly once, for its real
    time."""
    settings = settings.model_copy(update={"scw_budget_eur": 10_000.0})
    draw = random.Random(seed)
    fake, clock = FakeApi(), Clock()
    store = MemoryStore()
    shared = SharedMachine(fake, clock)
    waker = Waker(
        store, shared, Target("s1", "fr-par-2", "https://x", "L4-1-24G"), clock=clock,
        probe=lambda _: False,
    )  # fmt: skip
    link = StoredWake(store)
    demo = with_wake(settings, fake, clock, link)
    link.send_budget(dataclass_budget(settings))
    before = len(demo_minutes(settings))
    real: list[float] = []  # the minutes of each session that really ran
    since: float | None = None
    for _ in range(40):
        clock.now += draw.choice((3, 10, 45, 90, 300)) * 60
        step = draw.choice(("wake", "up", "stop", "look", "mac"))
        running = fake.by_id["s1"]["state"] == "running"
        if step == "wake" and not running:
            waker.wake()
            since = clock.now
        elif step == "up" and not running:
            demo.power_on(seen(fake), allow_cpu=False, only="L4-1-24G")
            fake.by_id["s1"]["modification_date"] = _iso(clock.now)
            since = clock.now
        elif step == "stop" and running:
            assert since is not None
            stop_at(fake, clock.now)
            real.append((clock.now - since) / 60)
            since = None
        elif step == "look":
            waker.status()
        elif step == "mac":
            demo.settle(seen(fake))
    clock.now += HOUR
    if since is not None:
        stop_at(fake, clock.now)
        real.append((clock.now - since) / 60)
    clock.now += HOUR
    waker.status()
    demo.settle(seen(fake))
    assert sorted(cast("list[int]", demo_minutes(settings)[before:])) == sorted(
        round(minutes) for minutes in real
    )
    state = read_state(demo.state_path)
    assert state.session_start is None
    assert state.wake_open is None


def dataclass_budget(settings: Settings) -> Budget:
    return Budget(0.0, settings.scw_budget_eur, 0.0, 0.0, 0.0, 8.0, 0.79)


# --- the wake page's files ------------------------------------------------------------------


def test_the_mac_reads_the_journal_and_writes_the_budget_in_the_store() -> None:
    store = MemoryStore()
    Journal(store).add({"start": 1.0, "type": "L4-1-24G", "before_stop": None})
    Journal(store).add({"end": 2.0, "of": 1.0})
    link = StoredWake(store)
    assert link.sessions() == [Session(1.0, "L4-1-24G", end=2.0)]
    budget = Budget(1.0, 95.0, 0.0, 3.0, 0.0, 8.0, 0.79)
    link.send_budget(budget)
    assert Budget(**json.loads(store.files["budget.json"])) == budget


def test_a_store_that_fails_is_unreachable_for_the_mac() -> None:
    store = MemoryStore()
    store.down = True
    link = StoredWake(store)
    with pytest.raises(WakeUnreachableError):
        link.sessions()
    with pytest.raises(WakeUnreachableError):
        link.send_budget(Budget(1.0, 95.0, 0.0, 3.0, 0.0, 8.0, 0.79))


def test_with_no_wake_function_no_store_is_asked(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)

    def no_link(_: Demo) -> WakeLink:
        raise AssertionError

    demo = replace(demo, wake_link=no_link)
    demo.settle(machine)
    demo.power_off(machine)


def test_the_old_machine_needs_no_journal(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo = with_old_machine(settings, fake, clock)

    def no_link(_: Demo) -> WakeLink:
        raise AssertionError

    clock.now += HOUR
    replace(demo, wake_link=no_link).settle(seen(fake))
    assert [line["purpose"] for line in ledger(settings)].count("wake machine") == 1


# --- deploying the wake function ----------------------------------------------------------------

FUNCTIONS = "/functions/v1beta1/regions/fr-par"
DOMAIN = "miroirwake-miroir-wake.functions.fnc.fr-par.scw.cloud"


class FakeFunctions:
    """The Serverless Functions API over `httpx.MockTransport`, one namespace at most."""

    def __init__(self) -> None:
        self.namespaces: list[JSON] = []
        self.functions: list[JSON] = []
        self.calls: list[str] = []
        self.bodies: list[str] = []
        self.uploads: list[httpx.Request] = []
        self.status = "ready"

    def __call__(self, request: httpx.Request) -> httpx.Response:  # noqa: PLR0911
        if request.url.host == "upload.example":
            self.uploads.append(request)
            return httpx.Response(200)
        path, method = request.url.path.removeprefix(FUNCTIONS), request.method
        self.calls.append(f"{method} {path}")
        body = cast("JSON", json.loads(request.content or b"{}"))
        self.bodies.append(request.content.decode())
        if path == "/namespaces":
            if method == "GET":
                return httpx.Response(200, json={"namespaces": self.namespaces})
            self.namespaces.append({**body, "id": "n1", "status": "ready"})
            return httpx.Response(200, json=self.namespaces[-1])
        if path == "/namespaces/n1":
            return httpx.Response(200, json=self.namespaces[0])
        if path == "/functions":
            if method == "GET":
                return httpx.Response(200, json={"functions": self.functions})
            self.functions.append({**body, "id": "f1", "domain_name": DOMAIN, "status": "created"})
            return httpx.Response(200, json=self.functions[-1])
        if path == "/functions/f1/upload-url":
            assert int(request.url.params["content_length"]) > 0
            return httpx.Response(200, json={"url": "https://upload.example/x", "headers": {}})
        if path == "/functions/f1/deploy":
            self.functions[0]["status"] = self.status
            return httpx.Response(200, json=self.functions[0])
        if method == "PATCH":
            self.functions[0].update(body)
            return httpx.Response(200, json=self.functions[0])
        if method == "DELETE":
            self.functions.clear()
            return httpx.Response(200, json={})
        return httpx.Response(200, json=self.functions[0])


def functions_api(settings: Settings, fake: FakeFunctions) -> FunctionsApi:
    return FunctionsApi(settings, httpx.Client(transport=httpx.MockTransport(fake)))


def deploying(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, link: WakeLink
) -> tuple[Demo, DemoMachine, FakeFunctions]:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    demo.power_off(machine)
    monkeypatch.setattr(wake_jobs, "wait_site", lambda *_: 1.0)
    settings.wake_art_dir.mkdir()
    for name in art_names():
        (settings.wake_art_dir / name).write_bytes(b"une image")
    built = settings.data_dir / "ui"  # tests run without Node
    (built / "dsfr" / "fonts").mkdir(parents=True)
    for name in FONTS:
        (built / "dsfr" / "fonts" / name).write_bytes(b"wOF2")
    monkeypatch.setattr(wake_jobs, "WEB_UI_BUILD", built)
    return (
        replace(demo, wake_link=lambda _: link, sleep=lambda _: None),
        seen(fake),
        FakeFunctions(),
    )


def no_bucket(_: Settings) -> None:
    pass


def test_the_function_is_made_small_at_rest_and_one_at_a_time(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo, machine, fake = deploying(settings, monkeypatch, FakeWake())
    url = deploy_wake(demo, machine, functions_api(settings, fake), bucket=no_bucket)
    assert url == f"https://{DOMAIN}"
    assert read_state(demo.state_path).wake_url == url
    made_one = fake.functions[0]
    assert made_one["name"] == "miroir-wake"
    assert made_one["handler"] == "wake_server.handle"
    assert made_one["min_scale"] == 0
    assert made_one["max_scale"] == 1
    assert made_one["memory_limit"] == 128
    assert made_one["timeout"] == "30s"
    assert made_one["privacy"] == "public"
    assert made_one["http_option"] == "redirected"
    assert made_one["environment_variables"] == {
        "WAKE_SERVER_ID": "s1",
        "WAKE_ZONE": "fr-par-2",
        "WAKE_SITE_URL": "https://51-15-1-2.sslip.io",
        "WAKE_TYPE": "L4-1-24G",
        "WAKE_REGION": "fr-par",
        "WAKE_BUCKET": "miroir-wake",
    }


def test_secrets_go_in_the_functions_secret_variables_only(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    demo, machine, fake = deploying(settings, monkeypatch, FakeWake())
    deploy_wake(demo, machine, functions_api(settings, fake), bucket=no_bucket)
    made_one = fake.functions[0]
    assert {
        s["key"]: s["value"]
        for s in cast("list[dict[str, str]]", made_one["secret_environment_variables"])
    } == {
        "WAKE_PASSWORD": PASSWORD,
        "WAKE_ACCESS_KEY": "SCWTESTACCESS",
        "WAKE_SECRET_KEY": "test-secret",
    }
    assert PASSWORD not in json.dumps(made_one["environment_variables"])
    assert "test-secret" not in json.dumps(made_one["environment_variables"])
    assert PASSWORD not in caplog.text
    assert "test-secret" not in caplog.text
    assert "X-Auth-Token" not in fake.uploads[0].headers


def test_the_function_runs_what_the_zip_holds(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo, machine, fake = deploying(settings, monkeypatch, FakeWake())
    deploy_wake(demo, machine, functions_api(settings, fake), bucket=no_bucket)
    assert fake.uploads[0].content == wake_zip(settings)
    assert fake.uploads[0].headers["Content-Type"] == "application/octet-stream"
    with zipfile.ZipFile(io.BytesIO(wake_zip(settings))) as archive:
        names = archive.namelist()
        assert names[:2] == ["wake_server.py", "wake_art.json"]
        assert sorted(names[2:]) == sorted(
            [*(f"oeuvres/{name}" for name in art_names()), *(f"polices/{n}" for n in FONTS)]
        )
        assert b"def handle(event" in archive.read("wake_server.py")


def test_the_budget_is_there_before_the_function_can_answer(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = FakeWake()
    demo, machine, fake = deploying(settings, monkeypatch, link)

    original = link.send_budget

    def sent(budget: Budget) -> None:
        assert fake.calls == []
        original(budget)

    link.send_budget = sent
    deploy_wake(demo, machine, functions_api(settings, fake), bucket=no_bucket)
    budget = link.budgets[-1]
    assert budget.spent_eur == pytest.approx(demo.ledger.total_eur())
    assert budget.cap_eur == settings.scw_budget_eur
    assert budget.session_hours == 8.0
    assert budget.eur_per_hour == DEMO_OFFER.eur_per_hour


def test_deploying_again_refreshes_the_same_function(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo, machine, fake = deploying(settings, monkeypatch, FakeWake())
    api = functions_api(settings, fake)
    first = deploy_wake(demo, machine, api, bucket=no_bucket)
    assert deploy_wake(demo, machine, api, bucket=no_bucket) == first
    assert len(fake.functions) == 1
    assert len(fake.namespaces) == 1
    assert len(fake.uploads) == 2
    assert fake.calls.count("POST /functions") == 1
    assert fake.calls.count("PATCH /functions/f1") == 1
    assert fake.calls.count("POST /functions/f1/deploy") == 2
    assert fake.functions[0]["redeploy"] is False


def test_a_deployment_is_refused_past_the_cap(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo, machine, fake = deploying(settings, monkeypatch, FakeWake())
    MachineLedger(settings.scaleway_dir / "spend.jsonl").record_cost(
        "earlier", "fr-par-2", "L40S", minutes=1, cost=46.0, purpose="embed"
    )
    with pytest.raises(RuntimeError, match="Scaleway cap"):
        deploy_wake(demo, machine, functions_api(settings, fake), bucket=no_bucket)
    assert fake.calls == []


def test_a_failed_deployment_says_why(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    demo, machine, fake = deploying(settings, monkeypatch, FakeWake())
    fake.status = "error"
    with pytest.raises(RuntimeError, match="the wake function failed"):
        deploy_wake(demo, machine, functions_api(settings, fake), bucket=no_bucket)


def test_removing_the_function_leaves_the_mac_free_of_it(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = FakeWake()
    demo, machine, fake = deploying(settings, monkeypatch, link)
    api = functions_api(settings, fake)
    deploy_wake(demo, machine, api, bucket=no_bucket)
    remove_wake(demo, machine, api)
    assert fake.functions == []
    assert read_state(demo.state_path).wake_url is None
    remove_wake(demo, machine, api)  # nothing left: no error


def test_a_session_from_the_page_keeps_the_function_until_it_is_billed(
    settings: Settings,
) -> None:
    fake, clock = FakeApi(), Clock()
    link = FakeWake()
    demo = with_wake(settings, fake, clock, link)
    link.journal = [Session(clock.now - 5, "L4-1-24G")]
    fake.by_id["s1"]["state"] = "running"
    functions = FakeFunctions()
    with pytest.raises(RuntimeError, match="still on"):
        remove_wake(demo, seen(fake), functions_api(settings, functions))
    assert read_state(demo.state_path).wake_url == WAKE_URL


def test_the_function_stays_when_its_journal_cannot_be_read(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    link = FakeWake()
    demo = with_wake(settings, fake, clock, link)
    link.reachable = False
    with pytest.raises(RuntimeError, match="cannot be checked"):
        remove_wake(demo, seen(fake), functions_api(settings, FakeFunctions()))
    assert read_state(demo.state_path).wake_url == WAKE_URL


def test_a_deployment_needs_the_images_of_the_works(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo, machine, fake = deploying(settings, monkeypatch, FakeWake())
    (settings.wake_art_dir / art_names()[0]).unlink()
    with pytest.raises(RuntimeError, match="demo wake-art"):
        deploy_wake(demo, machine, functions_api(settings, fake), bucket=no_bucket)
    assert fake.calls == []


def jpeg(width: int, height: int) -> bytes:
    out = io.BytesIO()
    PILImage.radial_gradient("L").resize((width, height)).save(out, "JPEG", quality=95)
    return out.getvalue()


def test_a_big_image_comes_out_small_and_light() -> None:
    small = small_jpeg(jpeg(1024, 700))
    assert len(small) <= wake_jobs.ART_BYTES
    assert PILImage.open(io.BytesIO(small)).size == (900, 615)


def test_a_small_image_is_never_enlarged() -> None:
    assert PILImage.open(io.BytesIO(small_jpeg(jpeg(400, 512)))).size == (400, 512)


def test_the_works_come_from_the_images_bucket(settings: Settings) -> None:
    keys: list[str] = []

    class Bucketful:
        def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:  # noqa: N803
            assert Bucket == "miroir-images"
            keys.append(Key)
            return {"Body": io.BytesIO(jpeg(64, 64))}

    assert prepare_art(settings, cast("S3Client", Bucketful())) == len(art_names())
    name = art_names()[0]
    assert f"full/{name[:2]}/{name}" in keys
    assert (settings.wake_art_dir / name).read_bytes().startswith(b"\xff\xd8")


def test_demo_wake_prints_the_address(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    demo, machine, _ = deploying(settings, monkeypatch, FakeWake())
    monkeypatch.setattr(cli_demo, "_need_demo", lambda: (demo, machine))
    monkeypatch.setattr(wake_jobs, "deploy_wake", lambda *_, **__: f"https://{DOMAIN}")
    done = CliRunner().invoke(cli_demo.app, ["wake"])
    assert done.exit_code == 0, done.output
    assert f"wake page at https://{DOMAIN}" in done.output


def test_the_wake_page_can_name_the_serving_machine(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo, machine, _ = deploying(settings, monkeypatch, FakeWake())
    plain = function_spec(demo, machine)
    named = function_spec(demo, machine, "POP2-HM-8C-64G")
    assert plain["environment_variables"]["WAKE_TYPE"] == DEMO_OFFER.commercial_type  # pyright: ignore[reportIndexIssue]
    assert named["environment_variables"]["WAKE_TYPE"] == "POP2-HM-8C-64G"  # pyright: ignore[reportIndexIssue]


def test_demo_destroy_takes_the_function_with_it(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo, machine, fake = deploying(settings, monkeypatch, FakeWake())
    api = functions_api(settings, fake)
    deploy_wake(demo, machine, api, bucket=no_bucket)
    monkeypatch.setattr(cli_demo, "_need_demo", lambda: (demo, machine))
    monkeypatch.setattr(wake_jobs, "FunctionsApi", lambda _: api)
    done = CliRunner().invoke(cli_demo.app, ["destroy", "--yes"])
    assert done.exit_code == 0, done.output
    assert fake.functions == []
    assert not demo.state_path.exists()


def test_removing_the_old_machine_pays_its_time_and_frees_its_address(
    settings: Settings,
) -> None:
    fake, clock = FakeApi(), Clock()
    demo = with_old_machine(settings, fake, clock)
    fake.reserved.append({"id": "ip2", "address": "151.115.1.2", "tags": [], "server": None})
    clock.now += 10 * HOUR
    old = remove_wake_machine(demo, seen(fake))
    assert old.server_id == "w1"
    assert "w1" not in fake.by_id
    assert [ip["id"] for ip in fake.reserved] == ["ip1"]
    line = next(line for line in ledger(settings) if line["purpose"] == "wake machine")
    assert line["cost_eur"] == pytest.approx(10 * wake_eur_per_hour("STARDUST1-S"), abs=1e-3)
    state = read_state(demo.state_path)
    assert (state.wake_type, state.wake_paid_until) == (None, None)
    demo.settle(seen(fake))  # no longer billed, and no warning that it went missing
    assert len([line for line in ledger(settings) if line["purpose"] == "wake machine"]) == 1


def test_removing_an_old_machine_that_is_not_there_says_so(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    demo, machine = made(settings, fake, clock)
    with pytest.raises(RuntimeError, match="no old wake machine"):
        remove_wake_machine(demo, machine)


def test_demo_wake_machine_remove_asks_first(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, clock = FakeApi(), Clock()
    demo = with_old_machine(settings, fake, clock)
    monkeypatch.setattr(cli_demo, "_need_demo", lambda: (demo, seen(fake)))
    done = CliRunner().invoke(cli_demo.app, ["wake-machine-remove"], input="n\n")
    assert done.exit_code == 1
    assert "w1" in fake.by_id
    done = CliRunner().invoke(cli_demo.app, ["wake-machine-remove", "--yes"])
    assert done.exit_code == 0, done.output
    assert "w1" not in fake.by_id


def test_demo_destroy_refuses_while_the_old_wake_machine_exists(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, clock = FakeApi(), Clock()
    demo = with_old_machine(settings, fake, clock)
    monkeypatch.setattr(cli_demo, "_need_demo", lambda: (demo, seen(fake)))
    done = CliRunner().invoke(cli_demo.app, ["destroy", "--yes"])
    assert done.exit_code == 1
    assert "s1" in fake.by_id


def test_demo_status_shows_the_wake_page_and_the_old_machine(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, clock = FakeApi(), Clock()
    demo = with_old_machine(settings, fake, clock)
    state = read_state(demo.state_path)
    write_state(demo.state_path, replace(state, wake_url=WAKE_URL))
    demo = replace(demo, wake_link=lambda _: FakeWake())
    monkeypatch.setattr(cli_demo, "_need_demo", lambda: (demo, seen(fake)))
    done = CliRunner().invoke(cli_demo.app, ["status"])
    assert done.exit_code == 0, done.output
    assert f"wake page {WAKE_URL}" in done.output
    assert "old wake machine https://151-115-1-2.sslip.io" in done.output
    assert "at rest €17.59 a month" in done.output  # the test's machine has no crop volume


def test_a_lost_wake_address_is_found_again(settings: Settings) -> None:
    """A checkout older than the wake page rewrites the notes without its address. The next
    command finds it on Scaleway, bills the page's sessions and sends the page its budget."""
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    write_state(demo.state_path, replace(read_state(demo.state_path), wake_url=None))
    demo = replace(demo, wake_address=lambda _: WAKE_URL)

    clock.now += HOUR
    demo.settle(seen(fake))

    assert read_state(demo.state_path).wake_url == WAKE_URL
    assert len(wake.budgets) == 1


def test_with_no_wake_page_found_nothing_is_sent(settings: Settings) -> None:
    fake, clock = FakeApi(), Clock()
    wake = FakeWake()
    demo = with_wake(settings, fake, clock, wake)
    write_state(demo.state_path, replace(read_state(demo.state_path), wake_url=None))
    demo = replace(demo, wake_address=lambda _: None)

    clock.now += HOUR
    demo.settle(seen(fake))

    assert read_state(demo.state_path).wake_url is None
    assert wake.budgets == []
