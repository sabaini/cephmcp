"""Settings, the CLI client, the HTTP front door and the process around them."""

from __future__ import annotations

import contextlib
import math
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import anyio
import anyio.lowlevel
import httpx2
import pytest
from conftest import FakeCli

from cephmcp import cli as cli_module
from cephmcp.ceph import (
    MAX_CONCURRENT_COMMANDS,
    CephClient,
    CephError,
    MicroCephClient,
    gather,
)
from cephmcp.cli import (
    BearerAuth,
    build_parser,
    is_loopback,
    main,
    settings_from,
    transport_security,
)
from cephmcp.config import _ENV, ENV_PREFIX, Settings, env_values, validate
from cephmcp.runner import CommandResult


class TestSettings:
    def parse(self, *argv: str, env: dict[str, str] | None = None) -> Settings:
        return settings_from(build_parser().parse_args(argv), env or {})

    def test_defaults_are_the_safe_ones(self) -> None:
        s = self.parse()
        assert s.mode == "read-only" and not s.admin and not s.destructive
        assert not s.allow_secrets and s.tls_verify and s.discover_exporters

    def test_environment_then_flags(self) -> None:
        env = {
            "CEPHMCP_MODE": "admin",
            "CEPHMCP_CEPH_CMD": "ssh node1 sudo ceph",
            "CEPHMCP_CEPH_EXPORTER_URLS": "http://a:9926, http://b:9926",
            "CEPHMCP_COMMAND_TIMEOUT": "5",
            "CEPHMCP_ALLOW_SECRETS": "yes",
            "UNRELATED": "x",
        }
        s = self.parse(env=env)
        assert s.admin and s.allow_secrets and s.command_timeout == 5.0
        assert s.ceph_cmd == ("ssh", "node1", "sudo", "ceph")
        assert s.ceph_exporter_urls == ("http://a:9926", "http://b:9926")
        flags = self.parse("--mode", "read-only", "--ceph-cmd", "lxc exec vm -- ceph", env=env)
        assert not flags.admin and flags.ceph_cmd == ("lxc", "exec", "vm", "--", "ceph")

    def test_flags(self) -> None:
        s = self.parse(
            "--mode", "admin", "--allow-destructive", "--insecure-tls", "--no-discover",
            "--ceph-exporter-url", "h1:9926", "--ceph-exporter-url", "h2:9926",
            "--prometheus-url", "http://prom:9090", "--ceph-name", "client.mcp",
        )  # fmt: skip
        assert s.destructive and not s.tls_verify and not s.discover_exporters
        assert s.ceph_exporter_urls == ("h1:9926", "h2:9926")
        assert s.prometheus_url == "http://prom:9090" and s.ceph_name == "client.mcp"

    def test_destructive_requires_admin(self) -> None:
        with pytest.raises(ValueError, match="requires mode 'admin'"):
            self.parse("--allow-destructive")
        with pytest.raises(ValueError, match="mode must be"):
            validate(Settings(mode="yolo"))  # type: ignore[arg-type]

    def test_bad_environment_values_name_the_variable(self) -> None:
        with pytest.raises(ValueError, match="CEPHMCP_COMMAND_TIMEOUT"):
            env_values({"CEPHMCP_COMMAND_TIMEOUT": "soon"})

    @pytest.mark.parametrize("word", ["ture", "2", "y es", "off;"])
    def test_a_switch_is_yes_or_no(self, word: str) -> None:
        """Nothing else is taken for a no: that would switch off TLS verification."""
        with pytest.raises(ValueError, match=r"CEPHMCP_TLS_VERIFY=.*expected yes or no"):
            env_values({"CEPHMCP_TLS_VERIFY": word})
        for yes, no in (("1", "0"), (" Yes", "NO"), ("on", "off"), ("TRUE", "False")):
            assert env_values({"CEPHMCP_RECORD": yes}) == {"record": True}
            assert env_values({"CEPHMCP_RECORD": no}) == {"record": False}

    def test_unknown_variables_are_pointed_out(self, caplog: pytest.LogCaptureFixture) -> None:
        env = {"CEPHMCP_ALLOW_SECRET": "1", "CEPHMCP_AUTH_TOKEN": "x", "CEPHMCP_LAB_CMD": "x"}
        assert not self.parse(env=env).allow_secrets
        assert [r.args for r in caplog.records] == [("CEPHMCP_ALLOW_SECRET",)]
        assert "is not a setting" in caplog.text

    def test_every_variable_that_is_named_otherwise_is_in_the_help(self) -> None:
        text = build_parser().format_help()
        options = {o for a in build_parser()._actions for o in a.option_strings}
        for suffix in _ENV:
            if "--" + suffix.lower().replace("_", "-") not in options:
                assert ENV_PREFIX + suffix in text, suffix

    @pytest.mark.parametrize(
        "wrong",
        [
            {"command_timeout": 0.0}, {"command_timeout": math.nan}, {"http_timeout": math.inf},
            {"http_timeout": -1.0}, {"connect_timeout": 0}, {"ceph_exporter_port": 0},
            {"osd_helper_port": 65536}, {"record_interval": math.nan}, {"record_interval": 1.0},
            {"history_days": math.inf}, {"history_max_osds": -1}, {"max_output_chars": 10},
        ],
    )  # fmt: skip
    def test_numbers_that_make_no_sense(self, wrong: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match=r"must|is not a port"):
            validate(Settings(**wrong))
        validate(Settings(history_max_osds=0))

    def test_record_only_needs_somewhere_to_record(self) -> None:
        for switch in ("--no-state", "--no-record"):
            with pytest.raises(ValueError, match="record-only records to disk"):
                self.parse("--record-only", switch)
        # What the environment says for the servers doesn't hold for the service.
        assert self.parse("--record-only", env={"CEPHMCP_RECORD": "no"}).state_dir


@pytest.mark.anyio
class TestCephClient:
    async def test_global_options_come_first(self, cli: FakeCli) -> None:
        seen: list[list[str]] = []

        async def spy(argv: list[str], **kwargs: Any) -> Any:
            seen.append(list(argv))
            return await cli(argv, **kwargs)

        s = Settings(ceph_cmd=("ceph",), ceph_conf="/c", ceph_keyring="/k", ceph_name="client.mcp")
        await CephClient(s, spy).json(["pg", "stat"])
        assert seen[0] == [
            "ceph", "--conf", "/c", "--keyring", "/k", "--name", "client.mcp",
            "--connect-timeout", "10", "--format", "json", "pg", "stat",
        ]  # fmt: skip

    async def test_ssh_prefix_quotes_arguments_for_the_remote_shell(self) -> None:
        s = Settings(ceph_cmd=("ssh", "node1", "sudo", "ceph"))
        argv = CephClient(s).build_argv(["osd", "pool", "get", "x; rm -rf /", "size"])
        assert argv[:4] == ["ssh", "node1", "sudo", "ceph"]
        assert argv[4:] == ["osd", "pool", "get", "'x; rm -rf /'", "size"]
        local = CephClient(Settings(ceph_cmd=("lxc", "exec", "vm", "--", "ceph")))
        assert local.build_argv(["a b"])[-1] == "a b"  # argv is passed through as is

    async def test_autodetect_prefers_ceph_then_microceph(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        found = {"microceph.ceph": "/snap/bin/microceph.ceph"}
        monkeypatch.setattr("cephmcp.ceph.shutil.which", found.get)
        assert CephClient(Settings()).prefix() == ["/snap/bin/microceph.ceph"]
        found["ceph"] = "/usr/bin/ceph"
        assert CephClient(Settings()).prefix() == ["/usr/bin/ceph"]

    async def test_snap_paths_are_found_without_PATH(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "cephmcp.ceph.os.access", lambda path, mode: path.startswith("/snap/bin/")
        )
        assert CephClient(Settings()).prefix() == ["/snap/bin/ceph"]
        assert MicroCephClient(Settings()).available

    async def test_nothing_installed(self) -> None:
        with pytest.raises(CephError, match="--ceph-cmd"):
            CephClient(Settings()).prefix()
        assert not MicroCephClient(Settings()).available

    async def test_failures(self, cli: FakeCli) -> None:
        client = CephClient(Settings(ceph_cmd=("ceph",)), cli)
        cli.fail("osd tree", "noise\n\nError EACCES: access denied", 13)
        with pytest.raises(
            CephError, match=r"(?s)`ceph osd tree` failed \(exit 13\).*access denied"
        ) as err:
            await client.json(["osd", "tree"])
        assert err.value.returncode == 13
        assert await client.try_json(["osd", "tree"], "fallback") == "fallback"
        cli.responses["status"] = "definitely not json"
        with pytest.raises(CephError, match="did not return JSON"):
            await client.json(["status"])
        cli.responses["status"] = ""
        assert await client.json(["status"]) is None

    async def test_no_message_tells_a_secret(self, cli: FakeCli) -> None:
        args = ["config", "set", "mgr", "mgr/dashboard/password", "hunter2"]
        for allowed in (False, True):
            client = CephClient(Settings(ceph_cmd=("ceph",), allow_secrets=allowed), cli)
            cli.fail(" ".join(args), "Error EINVAL: no")
            with pytest.raises(CephError, match="EINVAL") as failed:
                await client.run(args)
            del cli.failures[" ".join(args)]
            cli.responses[" ".join(args)] = "no json"
            with pytest.raises(CephError, match="did not return JSON") as unreadable:
                await client.json(args)
            for err in (failed, unreadable):
                assert ("hunter2" in str(err.value)) is allowed

    async def test_ceph_and_microceph_share_the_places(self) -> None:
        running = most = 0

        async def busy(argv: list[str], **kwargs: Any) -> CommandResult:
            nonlocal running, most
            running += 1
            most = max(most, running)
            await anyio.wait_all_tasks_blocked()
            running -= 1
            return CommandResult(argv, 0, "", "", 0.0)

        s = Settings(ceph_cmd=("ceph",), microceph_cmd=("microceph",))
        client = CephClient(s, busy)
        beside = MicroCephClient(s, busy, client)
        await gather(*[lambda c=c: c.run(["status"]) for c in (client, beside) * 10])
        assert most == MAX_CONCURRENT_COMMANDS


@pytest.mark.anyio
class TestGather:
    async def test_results_come_in_the_order_of_the_calls(self) -> None:
        async def after(turns: int) -> int:
            for _ in range(turns):
                await anyio.lowlevel.checkpoint()
            return turns

        assert await gather(lambda: after(5), lambda: after(1)) == [5, 1]
        assert await gather() == []

    async def test_a_failure_ends_the_others_and_comes_as_itself(self) -> None:
        async def fails() -> None:
            raise CephError("no")

        with pytest.raises(CephError, match="no"):
            await gather(anyio.sleep_forever, lambda: gather(fails, anyio.sleep_forever))

    async def test_an_order_to_stop_comes_before_a_failure(self) -> None:
        class Stop(BaseException):
            pass

        async def fails() -> None:
            await anyio.wait_all_tasks_blocked()
            raise CephError("no")

        async def stops_when_ended() -> None:
            try:
                await anyio.sleep_forever()
            finally:
                raise Stop

        with pytest.raises(Stop):
            await gather(fails, stops_when_ended)


class TestHttpFrontDoor:
    def test_loopback(self) -> None:
        assert is_loopback("127.0.0.1") and is_loopback("localhost") and is_loopback("::1")
        assert (
            not is_loopback("0.0.0.0") and not is_loopback("10.0.0.5") and not is_loopback("node1")
        )

    def test_refuses_to_expose_the_cluster_without_a_token(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CEPHMCP_AUTH_TOKEN", raising=False)
        with pytest.raises(SystemExit) as exit_info:
            main(["--transport", "http", "--host", "0.0.0.0"])
        assert exit_info.value.code == 2
        assert "without authentication" in capsys.readouterr().err

    def test_tls_needs_both_files(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            main(["--transport", "http", "--tls-cert", "cert.pem"])
        assert "--tls-cert and --tls-key" in capsys.readouterr().err

    def test_invalid_settings_exit_with_a_message(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            main(["--allow-destructive"])
        assert "requires mode 'admin'" in capsys.readouterr().err

    @pytest.mark.anyio
    async def test_bearer_token(self) -> None:
        reached: list[str] = []

        async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            reached.append(scope["type"])

        async def request(headers: list[tuple[bytes, bytes]]) -> list[dict[str, Any]]:
            sent: list[dict[str, Any]] = []

            async def send(message: dict[str, Any]) -> None:
                sent.append(message)

            await BearerAuth(app, "s3cret")({"type": "http", "headers": headers}, None, send)
            return sent

        assert await request([(b"authorization", b"Bearer s3cret")]) == []
        assert reached == ["http"]
        # The scheme has no case, and blanks around the token don't belong to it.
        assert await request([(b"authorization", b"bEARER  s3cret ")]) == []
        right, name = (b"authorization", b"Bearer s3cret"), b"authorization"
        for headers in (
            [],
            [(name, b"")],
            [(name, b"Bearer")],
            [(name, b"Bearer wrong")],
            [(name, b"s3cret")],
            [(name, b"Basic s3cret")],
            [(name, "Bearer s3cret\u00e9".encode())],
            [right, right],
            [right, (name, b"Bearer wrong")],
            [(b"x-authorization", b"Bearer s3cret")],
        ):
            sent = await request(headers)
            assert sent[0]["status"] == 401
        assert reached == ["http", "http"]
        # startup and shutdown events are not requests
        await BearerAuth(app, "s3cret")({"type": "lifespan"}, None, None)
        assert reached == ["http", "http", "lifespan"]

    @pytest.mark.parametrize("port", ["0", "65536", "-1"])
    def test_port(self, port: str, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            main(["--transport", "http", "--port", port])
        assert "is not a port" in capsys.readouterr().err

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "127.0.0.5", "::1"])
    def test_a_loopback_address_answers_to_its_own_names_only(self, host: str) -> None:
        rules = transport_security(host)
        assert rules is not None and rules.enable_dns_rebinding_protection
        own = f"[{host}]" if ":" in host else host
        assert {own, f"{own}:*", "localhost:*"} <= set(rules.allowed_hosts)
        assert {f"http://{own}:*", f"https://{own}:*"} <= set(rules.allowed_origins)

    def test_another_address_has_the_token_for_that(self) -> None:
        assert transport_security("0.0.0.0") is None and transport_security("node1") is None


CEPH = """\
#!/bin/sh
case "$*" in
  *fsid) echo abc-1 ;;
  *status) echo '{"health": {"status": "HEALTH_OK"}, "pgmap": {"bytes_used": 5}}' ;;
  *) echo "Error EINVAL: not here" >&2; exit 22 ;;
esac
"""


class TestProcess:
    """The program as a service manager runs it, with a stand-in for ceph."""

    @pytest.fixture
    def start(self, tmp_path: Path) -> Iterator[Callable[..., subprocess.Popen[str]]]:
        ceph = tmp_path / "ceph"
        ceph.write_text(CEPH)
        ceph.chmod(0o755)
        started: list[subprocess.Popen[str]] = []

        def run(*argv: str) -> subprocess.Popen[str]:
            command = [sys.executable, "-m", "cephmcp.cli", "--ceph-cmd", str(ceph)]
            env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
            started.append(
                subprocess.Popen(
                    [*command, "--state-dir", str(tmp_path / "state"), *argv],
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
            return started[-1]

        yield run
        for process in started:
            process.kill()
            process.communicate()

    @staticmethod
    def recorded(tmp_path: Path) -> tuple[int, int]:
        """(samples, leases) in the history file."""
        with closing(sqlite3.connect(tmp_path / "state" / "abc-1.db")) as db:
            tables = ("SELECT count(DISTINCT ts) FROM points", "SELECT count(*) FROM lease")
            return tuple(db.execute(query).fetchone()[0] for query in tables)  # type: ignore[return-value]

    def wait_for_a_sample(self, tmp_path: Path) -> None:
        until = time.monotonic() + 30
        while time.monotonic() < until:
            with contextlib.suppress(sqlite3.Error):
                if self.recorded(tmp_path) == (1, 1):
                    return
            time.sleep(0.05)
        pytest.fail("nothing was recorded")

    def test_recording_only_ends_in_order(
        self, start: Callable[..., subprocess.Popen[str]], tmp_path: Path
    ) -> None:
        process = start("--record-only")
        self.wait_for_a_sample(tmp_path)
        process.send_signal(signal.SIGTERM)
        out, err = process.communicate(timeout=30)
        assert process.returncode == 0 and out == "" and "Traceback" not in err
        assert "recording every 60s into" in err
        assert self.recorded(tmp_path) == (1, 0), "the next one can take over at once"

    def test_over_http(self, start: Callable[..., subprocess.Popen[str]], tmp_path: Path) -> None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        url = f"http://127.0.0.1:{port}/mcp"
        process = start("--transport", "http", "--port", str(port), "--auth-token", "s3cret")
        self.wait_for_a_sample(tmp_path)
        hello = {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        }  # fmt: skip
        accept = {"accept": "application/json, text/event-stream"}
        token = {"authorization": "Bearer s3cret"}
        with httpx2.Client(trust_env=False, headers=accept, timeout=20) as client:
            until = time.monotonic() + 20
            while True:
                try:
                    refused = client.post(url, json=hello)
                    break
                except httpx2.ConnectError:
                    assert time.monotonic() < until
                    time.sleep(0.05)
            assert (refused.status_code, refused.headers["www-authenticate"]) == (401, "Bearer")
            answer = client.post(url, json=hello, headers=token)
            assert answer.status_code == 200 and '"name":"cephmcp"' in answer.text
            # A web page that has its own name lead here, and one that sends from elsewhere.
            for lie, status in (({"host": "evil.example"}, 421), ({"origin": "http://x"}, 403)):
                assert client.post(url, json=hello, headers=token | lie).status_code == status
        process.send_signal(signal.SIGTERM)
        out, err = process.communicate(timeout=30)
        assert process.returncode == 0 and out == "" and "Traceback" not in err
        assert self.recorded(tmp_path) == (1, 0)

    def test_the_client_goes_away(
        self, start: Callable[..., subprocess.Popen[str]], tmp_path: Path
    ) -> None:
        process = start()
        self.wait_for_a_sample(tmp_path)
        out, err = process.communicate(timeout=30)  # closes its stdin
        assert process.returncode == 0 and out == "" and "Traceback" not in err
        assert self.recorded(tmp_path) == (1, 0)


@pytest.mark.anyio
async def test_check_reports_what_is_reachable(
    cli: FakeCli, net: Any, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli_module.build_server
    monkeypatch.setattr(
        cli_module,
        "build_server",
        lambda settings, **more: real(settings, runner=cli, transport=net.transport, **more),
    )
    assert await cli_module.check(Settings(ceph_cmd=("ceph",))) == 0
    out = capsys.readouterr().out
    assert "HEALTH_WARN" in out and "mode read-only" in out
    assert "mgr-prometheus" in out and "ceph-exporter" in out and "tools (" in out
    assert "cluster_status, " in out and "ceph_command" in out

    cli.fail("status", "[errno 2] RADOS object not found (error connecting to the cluster)", 1)
    assert await cli_module.check(Settings(ceph_cmd=("ceph",))) == 1
    assert "FAILED" in capsys.readouterr().out
