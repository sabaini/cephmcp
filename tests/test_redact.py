"""Secrets in what the tools return: found by shape, name and place, in data and in text.
Every one here is made up; SECRET is what must not come through."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import pytest
from conftest import FakeCli, Harness, advertise

from cephmcp.redact import (
    REDACTED,
    is_sensitive_name,
    redact_obj,
    redact_text,
    redact_words,
)

Make = Callable[..., Harness]
SECRET = "Mark3r"

# Options and settings of Ceph main and 20.2 (common/options, the managers' modules) that hold one.
HOLD_SECRETS = """
mgr/alerts/smtp_password mgr/cephadm/registry_password mgr/influx/password
mgr/dashboard/GRAFANA_API_PASSWORD mgr/dashboard/ISSUE_TRACKER_API_KEY
mgr/dashboard/RGW_API_ACCESS_KEY mgr/dashboard/RGW_API_SECRET_KEY mgr/dashboard/jwt_secret
rgw_crypt_default_encryption_key rgw_crypt_kmip_password rgw_crypt_s3_kms_encryption_keys
rgw_keystone_admin_password rgw_keystone_admin_token rgw_keystone_barbican_password rgw_ldap_secret
rgw_opa_token rgw_sts_client_secret rgw_sts_key
snmp_community snmp_v2_community snmp_v3_auth_password snmp_v3_priv_password initial_admin_password
monitor_password keepalived_password api_password client_secret cookie_secret ssl_key server_key
client_key encryption_key rgw_realm_token kmip_key monitor_ssl_key secret_access_key
default_webhook_urls
""".split()  # noqa: SIM905
# Those that only sound like it: how long, how many, where.
HOLD_NONE = """
mgr/dashboard/jwt_token_ttl mgr/dashboard/PROM_ALERT_CREDENTIAL_CACHE_TTL
mgr/dashboard/PWD_POLICY_ENABLED mgr/dashboard/PWD_POLICY_MIN_LENGTH
mgr/dashboard/USER_PWD_EXPIRATION_SPAN mgr/ceph_secrets/secrets_backend
bluestore_freelist_blocks_per_key rocksdb_bloom_bits_per_key ms_pq_max_tokens_per_priority
mon_auth_allow_insecure_key rgw_allow_notification_secrets_in_cleartext
rgw_crypt_vault_secret_engine rgw_crypt_vault_token_file rgw_keystone_admin_password_path
rgw_keystone_token_cache_size rgw_keystone_token_cache_ttl rgw_keystone_service_token_enabled
rgw_keystone_service_token_accepted_roles rgw_sts_token_introspection_url
rgw_swift_token_expiration keyring keyfile osd_max_backfills osd_memory_target public_network
server_tokens
""".split()  # noqa: SIM905


def test_names_of_cephs_own_options() -> None:
    assert [n for n in HOLD_SECRETS if not is_sensitive_name(n)] == []
    assert [n for n in HOLD_NONE if is_sensitive_name(n)] == []


SPEC = {
    "service_type": "container",
    "service_id": "exporter",
    "service_name": "container.exporter",
    "placement": {"hosts": ["node1"], "count": 1},
    "extra_container_args": ["--env", f"X={SECRET}"],
    "custom_configs": [{"mount_path": "/etc/x", "content": f"x {SECRET}"}],
    "spec": {
        "image": "quay.io/x:1",
        "ports": [9100],
        "privileged": True,
        "args": [f"--web.user={SECRET}"],
        "envs": [f"DB={SECRET}"],
        "files": {"etc/x.conf": f"a\n{SECRET}"},
        "user_data": {"default_receiver": SECRET},
        "credentials": {"snmp_community": SECRET, "snmp_v3_auth_username": SECRET},
        "password": 123454321,
        "a_new_field_of_the_next_release": SECRET,
    },
    "status": {"running": 1, "size": 1},
}

STRUCTURES: dict[str, Any] = {
    "config log": [
        {
            "version": 3,
            "changes": [
                {
                    "name": "mgr/mgr/influx/password",
                    "previous_value": SECRET,
                    "new_value": f"{SECRET}2",
                }
            ],
        }
    ],
    "config get": {"mgr/influx/password": {"value": SECRET, "section": "mgr", "mask": {}}},
    "config diff": {"diff": {"rgw_opa_token": {"default": "", "mon": SECRET, "final": SECRET}}},
    "config show": [
        {
            "name": "rgw_opa_token",
            "value": SECRET,
            "source": "mon",
            "overrides": [{"value": SECRET, "source": "file"}],
        }
    ],
    "a login in an address": {
        "name": "mgr/telegraf/address",
        "value": f"udp://me:{SECRET}@10.0.0.1:8094",
    },
    "json in a value": {
        "name": "mgr/mgr/dashboard/MULTICLUSTER_CONFIG",
        "value": json.dumps({"config": {"x": [{"user": "u", "token": SECRET}]}}),
    },
    "json in json in a value": {
        "value": json.dumps({"inner": json.dumps({"api_password": SECRET})})
    },
    "a map of keys": {"RGW_API_SECRET_KEY": {"realm": SECRET, "other": [SECRET]}},
    "arguments": {"args": ["--db-password", SECRET, f"--token={SECRET}"]},
    "a table": {"columns": ["option", "value"], "rows": [["snmp_community", SECRET]]},
    "a table of changes": {
        "columns": ["name", "new_value"],
        "rows": [["mgr/influx/password", SECRET]],
    },
    "users of the dashboard": {"username": "bob", "password": f"$2b$12${SECRET * 9}"},
    "an ssl key": {
        "x": f"-----BEGIN CERTIFICATE-----\nMII\n-----END CERTIFICATE-----\n"
        f"-----BEGIN PRIVATE KEY-----\n{SECRET}\n"
    },
    "a specification": [SPEC],
}


@pytest.mark.parametrize("name", STRUCTURES)
def test_structures(name: str) -> None:
    masked = redact_obj(STRUCTURES[name])
    assert SECRET not in json.dumps(masked) and REDACTED in json.dumps(masked)
    assert "123454321" not in json.dumps(masked)
    # The same as text: pretty, in a log line, and cut in the middle of what follows the secret.
    for text in (
        json.dumps(STRUCTURES[name], indent=2),
        f"x cmd={json.dumps(STRUCTURES[name])}: y",
    ):
        assert SECRET not in redact_text(text)
        assert redact_text(redact_text(text)) == redact_text(text)
        # An address without its end looks like one with a port; a specification has no names.
        if name not in ("a specification", "a login in an address"):
            assert SECRET not in redact_text(text[: text.rindex(SECRET) + len(SECRET)])


def test_what_a_specification_still_tells() -> None:
    [masked] = redact_obj([SPEC])
    assert masked["placement"] == SPEC["placement"] and masked["status"] == SPEC["status"]
    assert masked["spec"]["image"] == "quay.io/x:1" and masked["spec"]["ports"] == [9100]
    assert masked["spec"]["privileged"] is True
    osds = {
        "service_type": "osd",
        "service_id": "all",
        "spec": {"data_devices": {"rotational": 1, "model": "X"}, "osds_per_device": 2},
    }
    assert redact_obj(osds) == osds


def test_what_is_no_secret_stays() -> None:
    for harmless in (
        {"name": "mgr/dashboard/jwt_token_ttl", "value": "28800"},
        {"name": "osd_max_backfills", "value": "3", "previous_value": None},
        {"name": "secrets", "size": 3, "used": "1 GiB"},
        {"pg": "1.0", "cookie": 5, "num_tokens": 7, "up": [1, 2]},
        {"token": "", "password": None, "secret": False},
    ):
        assert redact_obj(harmless) == harmless


@pytest.mark.parametrize(
    "text",
    [
        f"osd_max_backfills 3 rgw_keystone_admin_password {SECRET}",
        f"a_token_ttl=5 password={SECRET}",
        f"{{password: {SECRET} with blanks, user: bob}}",
        f"password: {SECRET} with blanks\nuser: bob",
        f"secret: |\n  {SECRET}\n  {SECRET}\nuser: bob",
        f"snmp_community:\n  - {SECRET}\nuser: bob",
        f"mgr   advanced  mgr/influx/password  {SECRET} with {SECRET}  * ",
        f"Secret_Access_Key = '{SECRET} x';",
        f'"password": "{SECRET}\\" {SECRET}", "user": "bob"',
        f'x {{\\"token\\": \\"{SECRET}\\", \\"user\\": \\"bob\\"',
        f"http://bob:{SECRET}@{SECRET}@host/",
        f"Authorization: Bearer {SECRET}",
        f'"authorization": "Basic {SECRET}"',
        f"docker run -e PGPASSWORD={SECRET} --admin-password {SECRET} img",
        f"`ceph config set mgr mgr/x/password {SECRET} {SECRET}` failed",
    ],
)
def test_text(text: str) -> None:
    masked = redact_text(text)
    assert SECRET not in masked and REDACTED in masked
    assert masked == redact_text(masked)
    if "bob" in text:
        assert "bob" in masked


@pytest.mark.parametrize(
    "secret",
    [
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJib2IifQ.c2lnbmF0dXJl",
        "$2b$12$" + "abcdefghijk" * 5,
        "$6$salt$" + "./Ab09" * 14,
        "$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHQ$" + "aGFzaA" * 7,
        "AQ" + "B" * 36 + "==",
    ],
)
def test_a_shape_is_enough(secret: str) -> None:
    """With no name near it that would give it away."""
    assert redact_text(f"bob has {secret} now") == f"bob has {REDACTED} now"
    assert redact_obj({"x": [secret]}) == {"x": [REDACTED]}


def test_numbers() -> None:
    """A password may be one; most numbers beside such a word are counts and times."""
    assert redact_obj({"password": 12345, "client_secret": 7}) == {
        "password": REDACTED, "client_secret": REDACTED,
    }  # fmt: skip
    counts = {"token": 5, "max_key": 3, "secrets": 2, "token_uses": 9}
    assert redact_obj(counts) == counts


def test_command_lines() -> None:
    for words, shown in (
        (["config-key", "set", "mgr/x/secret", SECRET], "config-key set mgr/x/secret"),
        (["dashboard", "set-rgw-api-secret-key", SECRET], "dashboard set-rgw-api-secret-key"),
        (["cephadm", "registry-login", "r", "u", SECRET], "cephadm registry-login"),
        (["config", "set", "mgr", "x_password", f"--value={SECRET}"], "config set mgr x_password"),
    ):
        masked = " ".join(redact_words(words))
        assert SECRET not in masked and masked.startswith(shown)
    assert redact_words(["osd", "pool", "ls"]) == ["osd", "pool", "ls"]


def test_no_input_takes_long() -> None:
    n = 200_000
    started = time.perf_counter()
    for text in (
        "a" * n,
        "a=" * n,
        "a_b " * n,
        '[{"' * n,
        '{"a":[' * n,
        "\\" * n + '"',
        "eyJ" * n,
        "a://" * n,
        "-----BEGIN PRIVATE KEY-----" * (n // 20),
        "password:" + " " * n,
        "password='" * n,
        "$2b$" * n,
        "[" * n,
    ):
        redact_text(text + " password")
    assert time.perf_counter() - started < 10


@pytest.mark.anyio
class TestTools:
    """Every answer as the client gets it, in both formats."""

    @pytest.mark.parametrize("format", ["plain", "json"])
    @pytest.mark.parametrize(
        ("command", "said"),
        [
            ("config log 5", "config log"),
            ("config show osd.0", "config show"),
            ("config get mgr", "config get"),
            ("tell osd.0 config diff", "config diff"),
            ("orch ls --export", "a specification"),
            ("orch ls container", "a specification"),
            ("dashboard ac-user-show bob", "users of the dashboard"),
            ("config dump", "json in a value"),
        ],
    )
    async def test_no_secret_comes_through(
        self, harness: Make, cli: FakeCli, command: str, said: str, format: str
    ) -> None:
        data = STRUCTURES[said]

        def answer() -> str:
            if cli.formats.get(command) == "json" or not command.startswith(("orch", "config")):
                return json.dumps(data if isinstance(data, list) else [data])
            # As YAML and tables have it: nothing tells that the values are secrets.
            return f"envs:\n- DB={SECRET}\nVALUE\n{SECRET} {SECRET}\n"

        cli.responses[command] = answer
        advertise(cli, "dashboard ac-user-show [<username>]")
        async with harness() as h:
            failed, text = await h.raw("ceph_command", args=command.split(), format=format)
            assert not failed and SECRET not in text and REDACTED in text
        async with harness(allow_secrets=True) as h:
            assert SECRET in (await h.raw("ceph_command", args=command.split(), format=format))[1]

    async def test_what_cant_be_read_is_withheld(self, harness: Make, cli: FakeCli) -> None:
        cli.responses["config dump"] = f'[{{"name": "x", "value": "{SECRET}'
        async with harness() as h:
            message = await h.error("ceph_command", args=["config", "dump"])
        assert "withheld" in message and SECRET not in message

    async def test_one_value(self, harness: Make, cli: FakeCli) -> None:
        cli.responses["config get osd osd_memory_target"] = "4294967296\n"
        async with harness() as h:
            args = ["config", "get", "osd", "osd_memory_target"]
            assert await h.call("ceph_command", args=args) == 4294967296
            for name in ("rgw_opa_token", "mgr/x/snmp_community"):
                refused = await h.error("ceph_command", args=["config", "get", "mgr", name])
                assert "--allow-secrets" in refused

    async def test_config_get(self, harness: Make, cli: FakeCli) -> None:
        option = "rgw_keystone_admin_password"
        cli.responses[f"config get client.rgw {option}"] = f"{SECRET} {SECRET}\n"
        cli.set_json("config get client.rgw", {option: {"value": SECRET, "section": "client"}})
        cli.set_json("config show client.rgw", [{"name": option, "value": SECRET, "source": "mon"}])
        cli.set_json("config dump", [{"section": "client", "name": option, "value": SECRET}])
        ways: list[dict[str, Any]] = [
            {"who": "client.rgw", "option": option},
            {"who": "client.rgw"},
            {"who": "client.rgw", "running": True},
            {"who": "client.rgw", "option": option, "running": True},
            {},
        ]
        async with harness() as h:
            for arguments in ways:
                failed, text = await h.raw("config_get", **arguments)
                assert not failed and SECRET not in text and REDACTED in text, arguments
        async with harness(allow_secrets=True) as h:
            for arguments in ways:
                assert SECRET in (await h.raw("config_get", **arguments))[1], arguments

    async def test_microceph(self, harness: Make, cli: FakeCli) -> None:
        cli.microceph["cluster config list"] = f"0  rgw_opa_token  {SECRET}\n1  cluster_network  x"
        change = f"cluster config set rgw_opa_token {SECRET}"
        cli.microceph[change] = ""
        async with harness(mode="admin", microceph_cmd=("microceph",)) as h:
            listed = await h.raw("microceph_command", args=["cluster", "config", "list"])
            assert SECRET not in listed[1] and "cluster_network  x" in listed[1]
            await h.call("microceph_command", args=change.split())
            cli.failures[change] = (1, f"Error: bad value {SECRET} for rgw_opa_token={SECRET}", "")
            await h.error("microceph_command", args=change.split())
            for number in (1, 2):
                text = (await h.raw("change_log", change_id=number))[1]
                assert "cluster config set rgw_opa_token <redacted>" in text

    async def test_errors_and_the_journal(self, harness: Make, cli: FakeCli) -> None:
        command = ["config-key", "set", "mgr/x/password", SECRET]
        cli.fail(" ".join(command), f"Error EINVAL: password={SECRET} is too short")
        async with harness(mode="admin") as h:
            message = await h.error("ceph_command", args=command)
            assert SECRET not in message and "config-key set mgr/x/password" in message
            assert "too short" in message
            log = await h.raw("change_log", change_id=1)
            assert SECRET not in log[1] and "config-key set mgr/x/password" in log[1]
            store = await h.app.history.store()
            change = await h.app.history.call(store.change, 1)
            assert SECRET not in repr(change), "nor is it kept: nothing is undone from it"
