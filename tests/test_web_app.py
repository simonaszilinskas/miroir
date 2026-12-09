"""The website's API: login, sessions, rate limit, search, record pages, example photos."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image as PILImage

from miroir.config import Settings
from miroir.images import upload
from miroir.jobs import wake_server
from miroir.web import app as app_module
from miroir.web import auth
from miroir.web.app import create_app
from miroir.web.bundle import MANIFEST_FILE
from miroir.web.catalog import display_url
from miroir.web.chat import ChatService
from miroir.web.engine import SearchRequest, SearchResponse
from miroir.web.fake import LocalBackend
from miroir.web.ops import (
    read_env_password,
    set_secret,
    upload_file,
    upload_index,
    write_env_password,
)
from tests import web_helpers as h
from tests.helpers import MemoryStore

if TYPE_CHECKING:
    from fastapi import FastAPI
    from types_boto3_s3 import S3Client

PASSWORD = "test-mot-de-passe"


async def _fake_fetch(url: str) -> bytes:
    del url
    return h.photo(90)


PAGE = "<!doctype html><title>Miroir</title><div id=root></div>"


def built_page(folder: Path) -> Path:
    """A stand-in for the page `make ui` builds (tests run without Node)."""
    (folder / "assets").mkdir(parents=True)
    (folder / "index.html").write_text(PAGE)
    (folder / "assets" / "index.js").write_text("console.log('miroir')")
    return folder


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    engine, _ = h.engine(building=False)
    app = create_app(
        catalog=engine.catalog,
        backend=LocalBackend(engine),
        password=PASSWORD,
        session_key=b"k" * 32,
        secure_cookies=False,
        fetch=_fake_fetch,
        ui_dir=built_page(tmp_path / "ui"),
    )
    return TestClient(app)


def login(client: TestClient) -> None:
    assert client.post("/api/login", json={"password": PASSWORD}).status_code == 200


def test_the_built_page_loads_without_login(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert page.text == PAGE
    assert page.headers["cache-control"] == "no-cache"
    script = client.get("/static/assets/index.js")
    assert script.status_code == 200
    assert script.headers["cache-control"] == "no-cache"
    assert client.get("/static/assets/nothing.js").status_code == 404


def test_every_answer_carries_the_security_headers(client: TestClient) -> None:
    for answer in (client.get("/"), client.get("/static/assets/index.js"), client.get("/api/me")):
        policy = answer.headers["content-security-policy"]
        assert "script-src 'self';" in policy
        assert "frame-ancestors 'none'" in policy
        assert "https://iiif.prd.cloud.culture.fr " in policy  # an origin, not the IIIF path
        assert answer.headers["x-frame-options"] == "DENY"
        assert answer.headers["x-content-type-options"] == "nosniff"
        assert answer.headers["strict-transport-security"] == "max-age=31536000"
        assert "geolocation=(self)" in answer.headers["permissions-policy"]


def test_a_page_not_built_says_how_to_build_it(tmp_path: Path) -> None:
    engine, _ = h.engine(building=False)
    app = create_app(
        catalog=engine.catalog,
        backend=LocalBackend(engine),
        password=PASSWORD,
        session_key=b"k" * 32,
        ui_dir=tmp_path / "missing",
    )
    page = TestClient(app).get("/")
    assert page.status_code == 503
    assert "make ui" in page.text


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/me"),
        ("GET", "/api/facets"),
        ("POST", "/api/search"),
        ("POST", "/api/detect"),
        ("GET", "/api/entity/PA1"),
    ],
)
def test_the_api_needs_a_session(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path, json={"text": "église"})
    assert response.status_code == 401


def test_a_wrong_password_is_refused(client: TestClient) -> None:
    response = client.post("/api/login", json={"password": "non"})
    assert response.status_code == 401
    assert auth.COOKIE not in response.cookies


def test_logins_are_rate_limited(client: TestClient) -> None:
    codes = [client.post("/api/login", json={"password": "non"}).status_code for _ in range(7)]
    assert codes[: auth.LOGINS_PER_MINUTE] == [401] * auth.LOGINS_PER_MINUTE
    assert codes[-1] == 429


def test_login_sets_a_session_cookie(client: TestClient) -> None:
    login(client)
    assert client.get("/api/me").json() == {"ok": True}
    client.post("/api/logout")
    client.cookies.clear()
    assert client.get("/api/me").status_code == 401


def a_pass(*, password: str = PASSWORD, ttl: float = 60.0) -> str:
    return wake_server.make_pass(password, time.time() + ttl)


def enter(client: TestClient, token: str):
    return client.get(wake_server.PASS_PATH, params={"pass": token}, follow_redirects=False)


def test_a_pass_from_the_wake_page_opens_a_session_and_leaves_the_address_bar(
    client: TestClient,
) -> None:
    response = enter(client, a_pass())
    assert response.status_code == 303
    assert response.headers["location"] == "/"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "no-store"
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{auth.COOKIE}=")
    assert f"Max-Age={auth.SESSION_SECONDS}" in cookie
    assert "HttpOnly" in cookie
    assert "SameSite=lax" in cookie
    assert client.get("/api/me").json() == {"ok": True}


def test_a_session_from_a_pass_is_the_same_as_one_from_the_form(tmp_path: Path) -> None:
    engine, _ = h.engine(building=False)
    app = create_app(
        catalog=engine.catalog,
        backend=LocalBackend(engine),
        password=PASSWORD,
        session_key=b"k" * 32,
        ui_dir=built_page(tmp_path / "ui"),
    )
    cookie = enter(TestClient(app), a_pass()).headers["set-cookie"]
    assert "Secure" in cookie


@pytest.mark.parametrize(
    "token",
    [
        "",
        "x",
        "1.2",
        ".",
        "9" * 5000,
        a_pass(ttl=-1.0),
        a_pass(password="un-autre-mot-de-passe"),
        a_pass() + "0",
        a_pass()[:-1],
        wake_server.make_pass("", 9e9),
        f"{int(time.time()) + 999}.{a_pass().split('.')[1]}",
        wake_server.make_cookie(PASSWORD, time.time() + 60),
    ],
)
def test_a_bad_pass_goes_to_the_login_page_and_says_nothing(client: TestClient, token: str) -> None:
    response = enter(client, token)
    assert response.status_code == 303
    assert response.headers["location"] == "/"
    assert "set-cookie" not in response.headers
    assert response.content == b""
    assert client.get("/api/me").status_code == 401


def test_a_missing_pass_goes_to_the_login_page(client: TestClient) -> None:
    response = client.get(wake_server.PASS_PATH, follow_redirects=False)
    assert (response.status_code, response.headers["location"]) == (303, "/")
    assert "set-cookie" not in response.headers


def test_passes_are_rate_limited_like_logins(client: TestClient) -> None:
    for _ in range(auth.LOGINS_PER_MINUTE):
        enter(client, "faux")
    assert "set-cookie" not in enter(client, a_pass()).headers
    assert client.post("/api/login", json={"password": "non"}).status_code == 401  # apart


def test_the_pass_never_reaches_the_access_log() -> None:
    path = f"{wake_server.PASS_PATH}?pass=1793880000.abcdef"
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        "",
        0,
        '%s - "%s %s HTTP/%s" %d',
        ("1.2.3.4:1", "GET", path, "1.1", 303),
        None,
    )
    assert auth.HidePass().filter(record)
    assert "abcdef" not in record.getMessage()
    assert "1793880000" not in record.getMessage()
    assert wake_server.PASS_PATH in record.getMessage()


def test_the_app_installs_the_filter_once(client: TestClient) -> None:
    del client
    found = logging.getLogger("uvicorn.access").filters
    assert len([f for f in found if isinstance(f, auth.HidePass)]) == 1


def test_one_password_from_the_wake_page_to_a_logged_in_site(client: TestClient) -> None:
    class Machine:
        state = "stopped"

        def look(self) -> wake_server.Seen:
            return wake_server.Seen(self.state, 1.0, "L4-1-24G")

        def power_on(self) -> None:
            self.state = "running"

    machine = Machine()
    answers = {"up": False}
    target = wake_server.Target("s1", "fr-par-2", "https://site.test", "L4-1-24G")
    store = MemoryStore()
    budget = wake_server.Budget(1.0, 95.0, 0.0, time.time(), 0.0, 8.0, 0.79)
    store.files[wake_server.BUDGET_FILE] = json.dumps(asdict(budget)).encode()
    waker = wake_server.Waker(store, machine, target, probe=lambda _: answers["up"])
    pages = wake_server.Pages(waker, PASSWORD)
    posted = pages.respond("POST", "/", "1.2.3.4", f"password={PASSWORD}".encode())
    assert posted.location == "/attente"
    assert posted.cookie is not None
    cookie = posted.cookie.split(";")[0]
    assert pages.respond("GET", "/entrer", "1.2.3.4", b"", cookie).location == "/attente"
    answers["up"] = True
    location = pages.respond("GET", "/entrer", "1.2.3.4", b"", cookie).location
    assert location is not None
    response = client.get(location.removeprefix("https://site.test"), follow_redirects=False)
    assert (response.status_code, response.headers["location"]) == (303, "/")
    assert client.get("/api/me").json() == {"ok": True}


def test_a_tampered_or_expired_token_is_refused() -> None:
    sessions = auth.Sessions(b"secret")
    token = sessions.issue(now=1000.0)
    assert sessions.check(token, now=1001.0) is not None
    assert sessions.check(token[:-2] + "xx", now=1001.0) is None
    assert sessions.check(token, now=1000.0 + auth.SESSION_SECONDS + 1) is None
    assert auth.Sessions(b"other").check(token, now=1001.0) is None
    assert sessions.check("nonsense") is None


def test_searches_are_rate_limited_per_session(client: TestClient) -> None:
    login(client)
    codes = [
        client.post("/api/search", json={"text": "église"}).status_code
        for _ in range(auth.SEARCHES_PER_MINUTE + 1)
    ]
    assert set(codes[:-1]) == {200}
    assert codes[-1] == 429


def test_rate_limit_window_slides() -> None:
    limit = auth.RateLimit(2, window_s=60)
    assert limit.allow("a", now=0)
    assert limit.allow("a", now=1)
    assert not limit.allow("a", now=2)
    assert limit.allow("b", now=2)
    assert limit.allow("a", now=61)


def test_photo_search_returns_cards_and_a_type_guess(client: TestClient) -> None:
    login(client)
    image = base64.b64encode(h.photo(130)).decode()
    body = client.post(
        "/api/search", json={"image": f"data:image/png;base64,{image}", "filters": {}}
    ).json()
    assert body["mode"] == "photo"
    assert body["guessed_type"] == "object"
    assert body["cards"][0]["entity_id"] == "OBJ1"
    assert body["cards"][0]["matched"] == "Revers"
    assert body["cards"][0]["level"] in {"tres-proche", "proche", "ressemblance"}
    assert "match" not in body
    assert "credit" not in body["cards"][0]


def test_filters_reach_the_search(client: TestClient) -> None:
    login(client)
    image = base64.b64encode(h.photo(130)).decode()
    body = client.post(
        "/api/search", json={"image": image, "filters": {"collections": ["rose-valland"]}}
    ).json()
    assert [c["entity_id"] for c in body["cards"]] == ["OBJ2"]


def test_detect_returns_outlines_in_shares_of_the_photo(client: TestClient) -> None:
    login(client)
    image = base64.b64encode(h.photo(130)).decode()
    response = client.post("/api/detect", json={"image": f"data:image/jpeg;base64,{image}"})
    assert response.status_code == 200
    boxes = response.json()["boxes"]
    assert len(boxes) == 3
    for b in boxes:
        assert 0 <= b["x0"] < b["x1"] <= 1
        assert 0 <= b["y0"] < b["y1"] <= 1
        assert b["label"] == "painting"


def test_detect_needs_a_readable_photo_and_is_rate_limited(client: TestClient) -> None:
    login(client)
    assert client.post("/api/detect", json={"image": ""}).status_code == 422
    assert client.post("/api/detect", json={"image": "pas du base64!"}).status_code == 422
    image = base64.b64encode(h.photo(90)).decode()
    codes = [
        client.post("/api/detect", json={"image": image}).status_code
        for _ in range(auth.SEARCHES_PER_MINUTE)
    ]
    assert codes[-1] == 429
    assert client.post("/api/search", json={"text": "église"}).status_code == 200


def test_a_broken_photo_is_refused(client: TestClient) -> None:
    login(client)
    assert client.post("/api/search", json={"image": "pas du base64!"}).status_code == 422
    garbage = base64.b64encode(b"not an image").decode()
    assert client.post("/api/search", json={"image": garbage}).status_code == 422
    assert client.post("/api/search", json={"text": "  "}).status_code == 422


def test_record_page_groups_an_entity(client: TestClient) -> None:
    login(client)
    page = client.get("/api/entity/PA1").json()
    assert page["title"] == "Église Saint-Pierre"
    assert [r["ref"] for r in page["records"]] == ["AP1", "AP2"]
    assert page["photo_count"] == 2  # POP images only: the Commons photo is not shown
    assert [i["ref"] for i in page["images"]] == ["AP1", "AP2"]
    assert all("credit" not in i for i in page["images"])
    assert client.get("/api/entity/NOPE").status_code == 404


def test_a_record_page_gives_the_entity_and_the_notice_it_shows(client: TestClient) -> None:
    login(client)
    facts = {f["label"]: f["value"] for f in client.get("/api/entity/PA1").json()["facts"]}
    assert facts["Référence"] == "PA1 (notice AP1)"  # Mémoire photos of a Mérimée building


def test_example_photos_are_served_after_login(client: TestClient) -> None:
    assert client.get("/api/examples").status_code == 401
    login(client)
    examples = client.get("/api/examples").json()
    assert examples
    image = client.get(examples[0]["image_url"])
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/jpeg"


def test_the_password_line_in_env_is_replaced_not_duplicated(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=x\nMIROIR_APP_PASSWORD=old\n", encoding="utf-8")
    write_env_password(env, "new")
    assert env.read_text(encoding="utf-8") == "OPENROUTER_API_KEY=x\nMIROIR_APP_PASSWORD=new\n"
    assert read_env_password(env) == "new"
    assert read_env_password(tmp_path / "missing") is None


def test_the_password_stays_in_env_until_rotated(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    assert set_secret(env_file=env)
    first = read_env_password(env)
    assert first
    assert not set_secret(env_file=env)
    assert read_env_password(env) == first
    assert set_secret(rotate=True, env_file=env)
    assert read_env_password(env) not in (None, first)


class FakeS3:
    """Records what `upload_files` sends; no network."""

    def __init__(self) -> None:
        self.sent: dict[tuple[str, str], bytes] = {}

    def upload_file(self, filename: str, bucket: str, key: str, **_: object) -> None:
        self.sent[bucket, key] = Path(filename).read_bytes()


def test_web_upload_sends_every_bundle_file_to_the_index_bucket(settings: Settings) -> None:
    folder = settings.web_index_dir("small")
    folder.mkdir(parents=True)
    (folder / MANIFEST_FILE).write_text("{}", encoding="utf-8")
    (folder / "places.npz").write_bytes(b"places")
    fake = FakeS3()
    size = upload_index(settings, "small", cast("S3Client", fake))
    bucket = f"{settings.scw_bucket_prefix}-index"
    assert set(fake.sent) == {(bucket, f"small/{MANIFEST_FILE}"), (bucket, "small/places.npz")}
    assert size == 2 + len(b"places")

    again = FakeS3()
    upload_file(settings, "small", "places.npz", cast("S3Client", again))
    assert again.sent == {(bucket, "small/places.npz"): b"places"}


def test_generated_passwords_are_long_and_differ() -> None:
    first, second = auth.new_password(), auth.new_password()
    assert first != second
    assert len(first.replace("-", "")) == 12


def test_a_position_reaches_the_search_and_is_checked(client: TestClient) -> None:
    login(client)
    image = base64.b64encode(h.photo(130)).decode()
    body = {"image": image, "position": {"latitude": 43.6, "longitude": 1.44}}
    answer = client.post("/api/search", json=body)
    assert answer.status_code == 200
    assert answer.json()["nearby"] is None  # the test engine holds no places
    body["position"] = {"latitude": 123.0, "longitude": 1.44}
    assert client.post("/api/search", json=body).status_code == 422


def test_a_huge_body_is_refused_before_it_is_read(client: TestClient) -> None:
    """No session needed to send a body: the cap holds before login and before parsing."""
    too_big = app_module.MAX_BODY_BYTES + 1
    response = client.post(
        "/api/search", content=b"x" * too_big, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 413


def test_a_huge_body_sent_in_chunks_is_cut_off(client: TestClient) -> None:
    chunk = b"x" * (1 << 20)
    count = app_module.MAX_BODY_BYTES // len(chunk) + 2

    def chunks() -> Iterator[bytes]:
        for _ in range(count):
            yield chunk

    response = client.post(
        "/api/login", content=chunks(), headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 413


class _BrokenBackend(LocalBackend):
    async def search(self, request: SearchRequest) -> SearchResponse:
        del request
        msg = "a7.npy has 5 rows, the catalog 6"
        raise ValueError(msg)


def test_a_server_fault_is_a_500_not_an_unreadable_photo(tmp_path: Path) -> None:
    engine, _ = h.engine(building=False)
    app = create_app(
        catalog=engine.catalog,
        backend=_BrokenBackend(engine),
        password=PASSWORD,
        session_key=b"k" * 32,
        secure_cookies=False,
        ui_dir=built_page(tmp_path / "ui"),
    )
    broken = TestClient(app, raise_server_exceptions=False)
    login(broken)
    image = base64.b64encode(h.photo(130)).decode()
    response = broken.post("/api/search", json={"image": image})
    assert response.status_code == 500
    assert "lue" not in response.json()["detail"]


class _SlowBackend(LocalBackend):
    """Each search takes `SLOW_S`, and is counted."""

    calls = 0

    async def search(self, request: SearchRequest) -> SearchResponse:
        type(self).calls += 1
        await asyncio.sleep(SLOW_S)
        return await super().search(request)


SLOW_S = 0.75


def test_a_retry_waits_for_the_search_already_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module, "SEARCH_WAIT_S", 0.5)
    engine, _ = h.engine(building=False)
    app = create_app(
        catalog=engine.catalog,
        backend=_SlowBackend(engine),
        password=PASSWORD,
        session_key=b"k" * 32,
        secure_cookies=False,
        ui_dir=built_page(tmp_path / "ui"),
    )
    body = {"image": base64.b64encode(h.photo(130)).decode()}
    with TestClient(app) as slow:  # one event loop: the first call goes on between requests
        login(slow)
        assert slow.post("/api/search", json=body).status_code == 503
        assert slow.post("/api/search", json=body).status_code == 200  # joined the first call
        assert _SlowBackend.calls == 1
        other = {"image": base64.b64encode(h.photo(90)).decode()}
        assert slow.post("/api/search", json=other).status_code == 503
        assert _SlowBackend.calls == 2


def _slow_app(tmp_path: Path, backend: LocalBackend) -> FastAPI:
    return create_app(
        catalog=backend.engine.catalog,
        backend=backend,
        password=PASSWORD,
        session_key=b"k" * 32,
        secure_cookies=False,
        ui_dir=built_page(tmp_path / "ui"),
    )


def test_a_retry_collects_a_search_that_ended_while_the_page_waited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module, "SEARCH_WAIT_S", 0.5)
    monkeypatch.setattr(_SlowBackend, "calls", 0)
    engine, _ = h.engine(building=False)
    body = {"image": base64.b64encode(h.photo(130)).decode()}
    with TestClient(_slow_app(tmp_path, _SlowBackend(engine))) as slow:
        login(slow)
        assert slow.post("/api/search", json=body).status_code == 503
        time.sleep(SLOW_S)  # the search ends between the 503 and the page's next try
        assert slow.post("/api/search", json=body).status_code == 200
        assert _SlowBackend.calls == 1


class _FailsOnce(LocalBackend):
    calls = 0

    async def search(self, request: SearchRequest) -> SearchResponse:
        type(self).calls += 1
        if type(self).calls == 1:
            msg = "the GPU fell over"
            raise RuntimeError(msg)
        return await super().search(request)


def test_a_search_that_failed_is_not_kept_for_the_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_FailsOnce, "calls", 0)
    engine, _ = h.engine(building=False)
    body = {"image": base64.b64encode(h.photo(130)).decode()}
    with TestClient(_slow_app(tmp_path, _FailsOnce(engine))) as client:
        login(client)
        assert client.post("/api/search", json=body).status_code == 500
        assert client.post("/api/search", json=body).status_code == 200


class _Conversation:
    id = "c1"


class _QuietChat:
    """Opens conversations whose events stream ends at once."""

    def open(self, *args: object, **kwargs: object) -> _Conversation:
        del args, kwargs
        return _Conversation()

    def get(self, session: str, conversation_id: str) -> _Conversation:
        del session, conversation_id
        return _Conversation()

    async def stream(self, conversation: object, after: int) -> AsyncIterator[dict[str, object]]:
        del conversation, after
        for event in ():
            yield event


def _chat_client(tmp_path: Path) -> TestClient:
    engine, _ = h.engine(building=False)
    app = create_app(
        catalog=engine.catalog,
        backend=LocalBackend(engine),
        password=PASSWORD,
        session_key=b"k" * 32,
        secure_cookies=False,
        chat=lambda _: cast("ChatService", _QuietChat()),
        ui_dir=built_page(tmp_path / "ui"),
    )
    return TestClient(app)


def test_new_conversations_are_capped_per_session_per_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(auth, "CONVERSATIONS_PER_DAY", 2)
    monkeypatch.setattr(auth, "SEARCHES_PER_MINUTE", 100)
    chat = _chat_client(tmp_path)
    login(chat)
    codes = [chat.post("/api/chat/open", json={"text": "un pont"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    chat.cookies.clear()
    login(chat)  # another session has its own count
    assert chat.post("/api/chat/open", json={"text": "un pont"}).status_code == 200


def test_event_streams_and_wake_ups_are_rate_limited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(auth, "CALLS_PER_MINUTE", 3)
    chat = _chat_client(tmp_path)
    login(chat)
    body = {"conversation_id": "c1"}
    codes = [chat.post("/api/chat/events", json=body).status_code for _ in range(3)]
    assert codes == [200, 200, 200]
    assert chat.post("/api/chat/events", json=body).status_code == 429
    assert chat.post("/api/warm").status_code == 429


def test_a_photo_too_large_to_decode_is_unreadable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    login(client)
    monkeypatch.setattr(upload, "MAX_UPLOAD_PIXELS", 1000)
    image = base64.b64encode(h.photo(130)).decode()  # 64 x 48 = 3,072 px
    response = client.post("/api/search", json={"image": image})
    assert response.status_code == 422
    assert response.json()["detail"] == "Cette image n’a pas pu être lue."


def test_a_photo_in_another_format_is_unreadable(client: TestClient) -> None:
    login(client)
    out = io.BytesIO()
    PILImage.new("RGB", (64, 48), "grey").save(out, format="GIF")
    image = base64.b64encode(out.getvalue()).decode()
    assert client.post("/api/search", json={"image": image}).status_code == 422
    assert client.post("/api/detect", json={"image": image}).status_code == 200  # fake outlines


@pytest.mark.parametrize("path", ["/api/search", "/api/detect", "/api/chat/open"])
def test_a_photo_field_has_a_length_cap(client: TestClient, path: str) -> None:
    login(client)
    body = {"image": "A" * (app_module.MAX_PHOTO_CHARS + 4)}
    assert client.post(path, json=body).status_code == 422


def _plain_http_app(
    tmp_path: Path, fetch: Callable[[str], Awaitable[bytes]]
) -> tuple[TestClient, str]:
    """A site with one image on a host that has no https (`www2.culture.gouv.fr`)."""
    engine, _ = h.engine(building=False)
    image = engine.catalog.images[0]
    plain = replace(image, url="http://www2.culture.gouv.fr/Wave/a.jpg")
    engine.catalog.images = (plain, *engine.catalog.images[1:])
    app = create_app(
        catalog=engine.catalog,
        backend=LocalBackend(engine),
        password=PASSWORD,
        session_key=b"k" * 32,
        secure_cookies=False,
        fetch=fetch,
        ui_dir=built_page(tmp_path / "ui"),
    )
    return TestClient(app), image.image_id


def test_a_photo_on_a_plain_http_host_passes_through_the_site(tmp_path: Path) -> None:
    asked: list[str] = []

    async def fetch(url: str) -> bytes:
        asked.append(url)
        return b"jpeg"

    client, image_id = _plain_http_app(tmp_path, fetch)
    assert client.get(f"/api/photo/{image_id}").status_code == 401
    login(client)
    answer = client.get(f"/api/photo/{image_id}")
    assert answer.status_code == 200
    assert answer.headers["content-type"] == "image/jpeg"
    assert answer.content == b"jpeg"
    assert asked == ["http://www2.culture.gouv.fr/Wave/a.jpg"]


def test_the_photo_route_opens_no_other_address(tmp_path: Path) -> None:
    client, _ = _plain_http_app(tmp_path, _fake_fetch)
    login(client)
    assert client.get("/api/photo/not-an-image").status_code == 404
    other = cast("FastAPI", client.app).state.site.catalog.images[1].image_id
    assert client.get(f"/api/photo/{other}").status_code == 404


def test_a_photo_the_host_no_longer_serves_is_a_404(tmp_path: Path) -> None:
    async def fetch(url: str) -> bytes:
        raise httpx.ConnectError(url)

    client, image_id = _plain_http_app(tmp_path, fetch)
    login(client)
    assert client.get(f"/api/photo/{image_id}").status_code == 404


def test_a_card_never_points_a_browser_at_plain_http() -> None:
    image = replace(h.image("a", "e", "r"), url="http://www2.culture.gouv.fr/Wave/a.jpg")
    assert display_url(image, 400) == f"/api/photo/{image.image_id}"
