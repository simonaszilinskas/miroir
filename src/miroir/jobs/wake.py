"""The wake machine: a tiny Scaleway machine that stays on, with its own fixed address.

`create_wake` reserves a flexible IP and makes the machine, once. `install_wake` installs Caddy
(HTTPS for `<ip>.sslip.io`, as on the demo machine) and the wake page (`wake_server`, one
standard-library file run by systemd), and sends it the site's password and the project's
Scaleway key into root-only files, over SSH, on standard input: never on a command line, in
cloud-init or in a log. It also sends the ledger's total and the cap (`Demo.settle` sends them
again at each `demo` command). Run it again after a code change or a new password.

The key is the project's: it could not be narrowed to powering one machine on (the project key
may not create IAM keys), and Serverless is closed to it, hence a machine and not a function.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

from miroir.jobs import wake_server
from miroir.jobs.demo import (
    DEMO_OFFER,
    HOURS_PER_MONTH,
    WAKE_NAME,
    WAKE_OFFERS,
    WAKE_STATE,
    Demo,
    DemoMachine,
    demo_shell,
    find_wake,
    hostname,
    read_state,
    site_url,
    wait_site,
    wait_state,
    wake_eur_per_hour,
    write_state,
)
from miroir.jobs.scaleway import (
    BOOT_TIMEOUT_S,
    TAG,
    WAKE_TAG,
    Offer,
    ScalewayError,
    cloud_init,
    delete_machine,
    key_tag,
    out_of_stock,
)
from miroir.jobs.scw_run import Shell
from miroir.jobs.wake_server import (
    SECRETS_FILE,
    TARGET_FILE,
    WAKE_PORT,
    WAKE_ROOT,
    Target,
)

logger = logging.getLogger(__name__)

UNIT_NAME = "miroir-wake"
#: How long the first certificate may take.
PAGE_TIMEOUT_S = 5 * 60
#: `python3 -c` finds `wake_server` in the unit's working directory.
UNIT = f"""[Unit]
Description=Miroir wake page
After=network-online.target
Wants=network-online.target

[Service]
WorkingDirectory={WAKE_ROOT}
ExecStart=/usr/bin/python3 -c "import wake_server; wake_server.serve()"
Restart=always
RestartSec=5
NoNewPrivileges=yes
PrivateTmp=yes
ProtectHome=yes
ProtectSystem=strict
ReadWritePaths={WAKE_STATE}

[Install]
WantedBy=multi-user.target
"""


def wake_url(address: str) -> str:
    return site_url(address)


def caddyfile(address: str) -> str:
    """HTTPS for the machine's name; Caddy tells the page who the visitor is."""
    return f"{hostname(address)} {{\n\treverse_proxy 127.0.0.1:{WAKE_PORT}\n}}\n"


def _month(offer: Offer) -> float:
    return wake_eur_per_hour(offer.commercial_type) * HOURS_PER_MONTH


def create_wake(demo: Demo, demo_machine: DemoMachine, public_key: str) -> DemoMachine:
    """Reserve the flexible IP and make the machine, on the first of `WAKE_OFFERS` in stock
    whose first month, with one full demo session, stays under the cap. Once per project."""
    api = demo.api
    if find_wake(api) is not None:
        msg = "the wake machine exists already (`miroir demo status`)"
        raise RuntimeError(msg)
    demo.settle(demo_machine)
    hours = demo.settings.demo_max_hours
    errors: list[str] = []
    for offer in WAKE_OFFERS:
        try:
            demo.check_budget(hours, also_eur=_month(offer))
        except RuntimeError as err:
            errors.append(f"{offer.commercial_type}: {err}")
            continue
        try:
            return _make(demo, offer, public_key)
        except ScalewayError as err:
            if not out_of_stock(err):
                raise
            logger.warning("%s in %s: none free", offer.commercial_type, offer.zone)
            errors.append(f"{offer.commercial_type} in {offer.zone}: none free")
    raise RuntimeError("no wake machine could start:\n" + "\n".join(errors))


def _make(demo: Demo, offer: Offer, public_key: str) -> DemoMachine:
    api, zone = demo.api, offer.zone
    tags = [TAG, WAKE_TAG, key_tag(public_key)]
    ip = api.create_ip(zone, tags)
    logger.info("flexible IP %s reserved", ip.get("address"))
    try:
        server = api.create_server(offer, WAKE_NAME, tags, ip_id=str(ip["id"]))
    except ScalewayError:
        api.delete_ip(zone, str(ip["id"]))
        raise
    server_id = str(server["id"])
    now = demo.clock()
    state = read_state(demo.state_path)
    billed = replace(state, wake_type=offer.commercial_type, wake_paid_until=now)
    write_state(demo.state_path, billed)
    api.set_user_data(zone, server_id, "cloud-init", cloud_init(public_key))
    try:
        api.action(zone, server_id, "poweron")
    except ScalewayError:
        delete_machine(api, zone, server_id)
        write_state(demo.state_path, state)
        raise
    machine = DemoMachine(
        server_id, zone, "starting", str(ip.get("address")), None, offer.commercial_type
    )
    return wait_state(api, machine, "running", BOOT_TIMEOUT_S)


def install_wake(demo: Demo, demo_machine: DemoMachine, wake: DemoMachine, shell: Shell) -> str:
    """Install or refresh the wake page. Refused when one full session would pass the cap.
    Returns its address once it answers."""
    assert demo_machine.address is not None
    assert wake.address is not None
    state = demo.settle(demo_machine)
    demo.check_budget(demo.settings.demo_max_hours)
    secrets = json.dumps(demo.settings.wake_secrets()).encode()
    target = Target(
        demo_machine.server_id,
        demo_machine.zone,
        site_url(demo_machine.address),
        DEMO_OFFER.commercial_type,
    )
    shell.run(
        "command -v caddy >/dev/null || "
        "(apt-get -o DPkg::Lock::Timeout=300 update -qq && DEBIAN_FRONTEND=noninteractive "
        "apt-get -o DPkg::Lock::Timeout=300 install -y -qq caddy)",
        timeout=10 * 60,
    )
    shell.run(f"mkdir -p {WAKE_STATE} && chmod 700 {WAKE_ROOT} {WAKE_STATE}")
    shell.run(f"umask 077 && cat > {WAKE_ROOT}/{SECRETS_FILE}", stdin=secrets)
    shell.run(f"cat > {WAKE_ROOT}/{TARGET_FILE}", stdin=json.dumps(asdict(target)).encode())
    shell.run(f"cat > {WAKE_ROOT}/wake_server.py", stdin=Path(wake_server.__file__).read_bytes())
    link = demo.wake_link(demo, wake)
    link.send_budget(demo.budget(state, link.sessions()))
    shell.run(f"cat > /etc/systemd/system/{UNIT_NAME}.service", stdin=UNIT.encode())
    shell.run("cat > /etc/caddy/Caddyfile", stdin=caddyfile(wake.address).encode())
    shell.run(
        f"systemctl daemon-reload && systemctl enable {UNIT_NAME} caddy && "
        f"systemctl restart {UNIT_NAME} caddy",
        timeout=120,
    )
    url = wake_url(wake.address)
    wait_site(f"{url}/sante", PAGE_TIMEOUT_S)
    return url


def install_on(demo: Demo, demo_machine: DemoMachine, wake: DemoMachine) -> str:
    """`install_wake` over SSH with the demo's key, once the machine lets it in."""
    assert wake.address is not None
    shell = demo_shell(demo.settings, wake.address)
    shell.wait()
    return install_wake(demo, demo_machine, wake, shell)
