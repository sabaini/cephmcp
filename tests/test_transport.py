"""What a client says arrives as it is, however the command gets there."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from cephmcp.ceph import CephClient, CephError, MicroCephClient
from cephmcp.config import Settings
from cephmcp.transport import quoted, shells

KNOWN = {
    "ceph": 0,
    "/usr/bin/ceph": 0,
    "sudo ceph": 0,
    "sudo -u ceph -n ceph --cluster x": 0,
    "env CEPH_ARGS= ceph": 0,
    "timeout 20 ceph": 0,
    "timeout -k 5 20 sudo ceph": 0,
    "lxc exec vm -- ceph": 0,
    "lxc --project stordash exec node1 -T -- ceph": 0,
    "lxc exec ssh -- ceph": 0,
    "docker exec -i box ceph": 0,
    "docker exec -u root ssh ceph": 0,
    "docker exec -itu root box ceph": 0,
    "sudo -nu ops ceph": 0,
    "ssh -p22 -Jjump node1 ceph": 1,
    "kubectl -n rook-ceph exec -i deploy/rook-ceph-tools -- ceph": 0,
    "cephadm shell -- ceph": 0,
    "cephadm shell --fsid 1-2 -- ceph": 0,
    "ssh node1 ceph": 1,
    "ssh -- node1 ceph": 1,
    "ssh -p 22 -- node1 ceph": 1,
    "docker exec -- box ceph": 0,
    "/usr/bin/ssh -o BatchMode=yes -p 22 root@node1 sudo ceph": 1,
    "ssh -tt -J jump node1 -- sudo ceph": 1,
    "ssh ceph sudo ceph": 1,
    "timeout 20 ssh node1 ceph": 1,
    "sshpass -f /etc/pw ssh node1 ceph": 1,
    "env LANG=C nice -n 5 ssh node1 ceph": 1,
    "sudo -u ops ssh node1 ceph": 1,
    "ssh mynx lxc exec vm -- ceph": 1,
    "lxc exec vm -- ssh node1 ceph": 1,
    "ssh jump ssh node1 ceph": 2,
    "ssh node1 microceph.ceph": 1,
}
UNKNOWN = [
    "my-ssh node1 ceph",
    "/usr/local/bin/ssh-wrapper node1 ceph",
    "sudo /opt/run-on node1 ceph",
    "timeout 20 my-ssh node1 ceph",
    "sh -c ceph",
    "sudo bash -c ceph",
    "docker exec box my-ssh node1 ceph",
    "docker run image ceph",
    "ssh node1 my-shell ceph",
    "ssh node1",
    "lxc exec vm",
    "lxc ceph",
    "sudo",
    "sudo -i ceph",
    "sudo -ns ceph",
    "sudo --login ceph",
    "sudo -nu ceph my-ssh node1 ceph",
]


@pytest.mark.parametrize("prefix", KNOWN)
def test_known_ways(prefix: str) -> None:
    assert shells(prefix.split()) == KNOWN[prefix]


@pytest.mark.parametrize("prefix", UNKNOWN)
def test_unknown_ways(prefix: str) -> None:
    assert shells(prefix.split()) is None


NASTY = ["a b", "x; touch owned", "$(touch owned)", "`touch owned`", "'", '"', "\\", "*", "~", "",
         "a\tb", "--name=a|touch owned", "{\"a\": [1]}", "#", "!!", "&& touch owned"]  # fmt: skip


@pytest.mark.parametrize("prefix", ["ceph", "ssh n ceph", "timeout 9 ssh n ceph",
                                    "ssh n ssh m ceph", "env A=b ssh n sudo ceph"])  # fmt: skip
def test_arguments_arrive_as_they_are(tmp_path: Path, prefix: str) -> None:
    """Through stand-ins that do what the programs do: ssh has a shell run what it was given."""
    programs = {
        "ssh": 'shift; exec sh -c "$*"',
        "sudo": 'exec "$@"',
        "ceph": 'for each in "$@"; do printf "%s\\0" "$each"; done',
    }
    for name, does in programs.items():
        (tmp_path / name).write_text(f"#!/bin/sh\n{does}\n")
        (tmp_path / name).chmod(0o755)
    argv = CephClient(Settings(ceph_cmd=tuple(prefix.split()))).build_argv(NASTY)
    ran = subprocess.run(
        argv,
        capture_output=True,
        cwd=tmp_path,
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        check=True,
    )
    assert ran.stdout.decode().split("\0")[:-1] == NASTY
    assert not (tmp_path / "owned").exists()


def test_only_plain_arguments_go_an_unknown_way() -> None:
    client = CephClient(Settings(ceph_cmd=("my-ssh", "node1", "ceph")))
    plain = ["osd", "pool", "get", "vms", "--conf=/etc/ceph/a.conf", "client.x@y"]
    assert client.build_argv(plain) == ["my-ssh", "node1", "ceph", *plain]
    for nasty in NASTY:
        with pytest.raises(CephError, match="is not passed on"):
            client.build_argv(["osd", "pool", "get", nasty])
    with pytest.raises(CephError) as refused:
        client.build_argv(["config-key", "set", "x/password", "Mark3r with blanks"])
    assert "Mark3r" not in str(refused.value)


def test_microceph_too() -> None:
    client = MicroCephClient(Settings(microceph_cmd=("timeout", "9", "ssh", "n", "microceph")))
    assert client.build_argv(["disk", "add", "a b"])[-1] == "'a b'"


def test_quoting() -> None:
    assert quoted(["a b", "c"], 0) == ["a b", "c"]
    assert quoted(["a b", "c"], 1) == ["'a b'", "c"]
    with pytest.raises(ValueError, match="a b"):
        quoted(["c", "a b"], None)
