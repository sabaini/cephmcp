"""Running commands, for real: nothing here is faked but the commands."""

from __future__ import annotations

import sys
from pathlib import Path

import anyio
import pytest

from cephmcp import runner
from cephmcp.runner import CommandError, run_command

pytestmark = pytest.mark.anyio


def python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


async def test_output_status_and_input() -> None:
    code = "import sys; print(sys.stdin.read()[::-1]); print('no', file=sys.stderr); sys.exit(3)"
    result = await run_command(python(code), input=b"abc")
    assert (result.returncode, result.stdout, result.stderr) == (3, "cba\n", "no\n")
    assert not result.truncated


async def test_a_command_may_leave_its_input_unread() -> None:
    """More than fits a pipe, so that writing it fails: what the command said counts."""
    code = "import os, sys; os.close(0); print('Error EINVAL: no', file=sys.stderr); sys.exit(22)"
    result = await run_command(python(code), input=b"x" * (4 << 20), timeout=20)
    assert (result.returncode, result.stderr) == (22, "Error EINVAL: no\n")


async def test_input_ends_where_it_ends() -> None:
    result = await run_command(["cat"], input=b"", timeout=20)
    assert (result.returncode, result.stdout) == (0, "")


async def test_too_much_output_is_cut_not_stuck(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "MAX_STDOUT", 1000)
    monkeypatch.setattr(runner, "MAX_STDERR", 10)
    code = "import sys; sys.stdout.write('o' * 500_000); sys.stderr.write('e' * 500_000)"
    result = await run_command(python(code), timeout=20)
    assert (result.stdout, result.stderr) == ("o" * 1000, "e" * 10)
    assert result.truncated and result.returncode == 0


@pytest.mark.parametrize("repeat", [1, runner.LARGE])
async def test_output_that_is_no_utf8(repeat: int) -> None:
    code = f"import sys; sys.stdout.buffer.write(b'a\\xff' * {repeat})"
    assert (await run_command(python(code), timeout=20)).stdout == "a\ufffd" * repeat


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "no command given"),
        (["/nowhere/ceph", "SECRET"], "command not found: /nowhere/ceph"),
        (["/", "SECRET"], "permission denied running /"),
        (["cat", "SECRET" * 100_000], "cannot run cat: Argument list too long"),
    ],
)
async def test_what_cannot_be_run(argv: list[str], message: str) -> None:
    with pytest.raises(CommandError) as caught:
        await run_command(argv)
    assert str(caught.value) == message


async def test_a_file_that_is_no_program(tmp_path: Path) -> None:
    script = tmp_path / "ceph"
    script.write_bytes(b"\x7fELF, or not")
    script.chmod(0o755)
    with pytest.raises(CommandError, match=f"cannot run {script}: "):
        await run_command([str(script)])


async def test_timeout_and_cancelling_end_the_command(tmp_path: Path) -> None:
    async def gone(pid_file: Path) -> bool:
        pid = pid_file.read_text()
        with anyio.move_on_after(10):
            while Path(f"/proc/{pid}").exists():
                await anyio.sleep(0.01)
        return not Path(f"/proc/{pid}").exists()

    def hang(pid_file: Path) -> list[str]:
        code = f"import os, time; open({str(pid_file) + '.new'!r}, 'w').write(str(os.getpid()));"
        code += f"os.rename({str(pid_file) + '.new'!r}, {str(pid_file)!r}); time.sleep(60)"
        return python(code)

    with pytest.raises(CommandError, match="timed out after 2s"):
        await run_command(hang(tmp_path / "timeout"), timeout=2)
    assert await gone(tmp_path / "timeout")

    async with anyio.create_task_group() as tg:
        tg.start_soon(run_command, hang(tmp_path / "cancel"))
        with anyio.fail_after(20):
            while not (tmp_path / "cancel").exists():
                await anyio.sleep(0.01)
        tg.cancel_scope.cancel()
    assert await gone(tmp_path / "cancel")
