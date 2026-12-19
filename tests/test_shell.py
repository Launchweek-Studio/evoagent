"""shell.py: one long-lived, sentinel-delimited bash session."""
from __future__ import annotations

import asyncio

from evoagent.sandbox.docker_sandbox import DockerSandbox
from evoagent.sandbox.shell import Shell, truncate

from conftest import IMAGE


def with_shell(body, **kw):
    async def go():
        sh = Shell(["bash", "--noprofile", "--norc"], **kw)
        await sh.start()
        try:
            return await body(sh)
        finally:
            await sh.close()
    return asyncio.run(go())


def test_cd_tmp_then_pwd_returns_tmp():
    async def body(sh):
        return await sh.run("cd /tmp", 10), await sh.run("pwd", 10)
    cd, pwd = with_shell(body)
    assert cd.exit_code == 0
    assert pwd.output == "/tmp\n" and pwd.exit_code == 0  # output is verbatim


def test_env_exit_code_wall_time_and_render():
    async def body(sh):
        await sh.run("export EVO_X=42", 10)
        return await sh.run("echo $EVO_X", 10), await sh.run("printf partial; (exit 3)", 10)
    echo, failed = with_shell(body)
    assert echo.output == "42\n"
    assert failed.output == "partial" and failed.exit_code == 3
    assert failed.render().endswith(f"[exit code: 3 | wall time: {failed.wall_s:.2f}s]")


def test_commands_cannot_read_the_shell_pipe_and_syntax_errors_do_not_hang():
    async def body(sh):
        return await sh.run("cat", 5), await sh.run("if then fi (", 5), await sh.run("echo alive", 5)
    cat, syntax, alive = with_shell(body)
    assert cat.exit_code == 0 and not cat.timed_out
    assert syntax.exit_code not in (0, None) and "syntax error" in syntax.output  # 1 or 2 by bash version
    assert alive.output == "alive\n"


def test_timeout_kills_the_command_but_keeps_shell_state():
    async def body(sh):
        await sh.run("cd /tmp", 5)
        return await sh.run("sleep 30", 1), await sh.run("pwd", 5)
    slow, pwd = with_shell(body)
    assert slow.timed_out and slow.exit_code == 137 and slow.wall_s < 10
    assert pwd.output == "/tmp\n"


def test_stuck_builtin_restarts_the_shell():
    async def body(sh):
        await sh.run("cd /tmp", 5)
        return await sh.run("while :; do :; done", 0.5), await sh.run("pwd", 5)
    loop, pwd = with_shell(body, grace_s=0.5)
    assert loop.timed_out and loop.exit_code is None and "restarted" in loop.note
    assert pwd.exit_code == 0 and pwd.output != "/tmp\n" and "new shell" in pwd.note


def test_exit_starts_a_new_shell_on_the_next_command():
    async def body(sh):
        return await sh.run("exit 4", 5), await sh.run("echo back", 5)
    gone, back = with_shell(body)
    assert gone.exit_code == 4 and "shell exited" in gone.note
    assert back.output == "back\n" and "new shell" in back.note


def test_long_output_keeps_head_and_tail():
    async def body(sh):
        return await sh.run("seq 1 300000", 30)  # ~2 MB: exercises the in-flight memory bound too
    res = with_shell(body, max_output=2000)
    assert res.exit_code == 0
    assert res.output.startswith("1\n2\n3\n") and res.output.endswith("299999\n300000\n")
    assert "characters omitted" in res.output and len(res.output) < 2200


def test_truncate():
    assert truncate("short", 100) == "short"
    cut = truncate("a" * 50 + "b" * 50, 20)
    assert cut.startswith("a" * 10) and cut.endswith("b" * 10) and "[80 characters omitted]" in cut


def test_cd_tmp_then_pwd_in_the_docker_sandbox(docker_client):
    async def go():
        async with DockerSandbox(IMAGE, client=docker_client) as box:
            sh = await box.shell()
            try:
                cd, pwd = await sh.run("cd /tmp", 10), await sh.run("pwd", 10)
                slow, again = await sh.run("sleep 30", 1), await sh.run("pwd", 10)
                who = await sh.run("whoami", 10)
            finally:
                await sh.close()
        return cd, pwd, slow, again, who
    cd, pwd, slow, again, who = asyncio.run(go())
    assert cd.exit_code == 0 and pwd.output == "/tmp\n"
    assert slow.timed_out and slow.exit_code == 137 and again.output == "/tmp\n"  # killed via pgrep in-container
    assert who.output == "agent\n"


def test_breaking_path_does_not_break_the_shell():
    async def body(sh):
        await sh.run("export PATH=/nowhere", 5)
        return await sh.run("echo $PATH", 5), await sh.run("export PATH=/usr/bin:/bin; echo fixed", 5)
    broken, fixed = with_shell(body)
    assert broken.output == "/nowhere\n" and fixed.output == "fixed\n"


def test_a_timeout_spares_background_jobs_started_earlier():
    async def body(sh):
        await sh.run("sleep 60 & echo $! > /tmp/evo-bg-$$", 5)
        slow = await sh.run("sleep 30", 1)
        alive = await sh.run("kill -0 $(cat /tmp/evo-bg-$$) && echo alive; kill $(cat /tmp/evo-bg-$$)", 5)
        return slow, alive
    slow, alive = with_shell(body)
    assert slow.timed_out and alive.output == "alive\n"


def test_redirecting_the_shells_stdout_does_not_lose_the_sentinel():
    async def body(sh):
        return await sh.run("exec >/dev/null", 5), await sh.run("echo hidden; exit 7", 5)
    redirected, after = with_shell(body)
    assert redirected.exit_code == 0 and not redirected.timed_out
    assert after.exit_code == 7 and after.output == "hidden\n"  # each command's stdout is captured


def test_closing_stdout_does_not_wedge_the_shell():
    async def body(sh):
        await sh.run("exec >&-", 5)
        return await sh.run("echo back", 5)
    assert with_shell(body).output == "back\n"


def test_a_timeout_spares_every_stage_of_earlier_pipelines_and_disowned_jobs():
    async def body(sh):
        await sh.run("set -C; (while :; do echo tick; sleep 0.1; done) | cat >/dev/null & "
                     "sleep 60 & disown; echo $! > /tmp/evo-dis-$$", 5)
        before = (await sh.run("pgrep -P $$ | wc -l", 5)).output.strip()
        await sh.run("sleep 30", 1)
        after = (await sh.run("pgrep -P $$ | wc -l", 5)).output.strip()
        await sh.run("pkill -P $$; kill $(cat /tmp/evo-dis-$$)", 5)
        return before, after
    before, after = with_shell(body)
    assert int(before) >= 3 and after == before


def test_waiting_on_a_spared_job_kills_it_but_keeps_the_shell():
    async def body(sh):
        await sh.run("cd /tmp; export KEEP=1; sleep 100 &", 5)
        waited = await sh.run("wait", 0.5)
        return waited, await sh.run("pwd; echo $KEEP", 5)
    waited, state = with_shell(body, grace_s=0.5)
    assert waited.timed_out and waited.exit_code is not None and "background jobs" in waited.note
    assert state.output == "/tmp\n1\n"
