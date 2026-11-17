"""The memory guard: limits of Linux control groups, process trees from /proc, and a live run over its limit."""
import os
import subprocess
import sys
import textwrap

from grism_postproc import memory
from grism_postproc.memory import GB


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_control_group_limits(tmp_path):
    # cgroup v2, a batch job: its group has an 8 GB limit, the job step below it none; 6 GB used, 1 GB of it
    # inactive file cache
    v2 = tmp_path / "v2"
    write(v2 / "job_1/memory.max", f"{8 * GB}\n")
    write(v2 / "job_1/memory.current", f"{6 * GB}\n")
    write(v2 / "job_1/memory.stat", f"anon {5 * GB}\ninactive_file {GB}\n")
    write(v2 / "job_1/step_0/memory.max", "max\n")
    write(v2 / "job_1/step_0/memory.current", f"{6 * GB}\n")
    write(tmp_path / "own_v2", "0::/job_1/step_0\n")
    groups = memory.control_groups(v2, tmp_path / "own_v2")
    assert memory.group_memory(groups, 64 * GB) == (8 * GB, 0.375)
    # cgroup v1 in a container: its group is the root of the memory hierarchy; 3 GB of 4 used, 1 GB of it cache
    v1 = tmp_path / "v1/memory"
    write(v1 / "memory.limit_in_bytes", f"{4 * GB}\n")
    write(v1 / "memory.usage_in_bytes", f"{3 * GB}\n")
    write(v1 / "memory.stat", f"total_inactive_file {GB}\n")
    write(tmp_path / "own_v1", "12:cpu,cpuacct:/docker/abc\n9:memory:/docker/abc\n")
    groups = memory.control_groups(tmp_path / "v1", tmp_path / "own_v1")
    assert memory.group_memory(groups, 64 * GB) == (4 * GB, 0.5)
    # cgroup v1 without a limit says so with a huge number
    write(v1 / "memory.limit_in_bytes", "9223372036854771712\n")
    assert memory.group_memory(groups, 64 * GB) == (None, None)


def test_process_tree_from_proc(tmp_path):
    # process 100 runs a worker 101 (a name with spaces and parentheses), which runs 102; 200 is unrelated
    for pid, name, ppid in ((100, "python", 1), (101, "py (worker 1)", 100), (102, "fork", 101), (200, "x", 1)):
        write(tmp_path / f"{pid}/stat", f"{pid} ({name}) S {ppid} {pid} 0 0\n")
    write(tmp_path / "100/smaps_rollup", "Rss:   3000 kB\nPss:   2000 kB\nPss_Anon:   1500 kB\n")
    write(tmp_path / "101/statm", "1000 250 10 1 0 200 0\n")                   # no smaps_rollup: resident pages
    write(tmp_path / "102/smaps_rollup", "Pss:    500 kB\n")
    write(tmp_path / "200/smaps_rollup", "Pss: 99999 kB\n")
    (tmp_path / "self").mkdir()
    used, pids = memory.linux_tree(100, str(tmp_path))
    assert used == 2500 * 1024 + 250 * os.sysconf("SC_PAGE_SIZE") and sorted(pids) == [101, 102]


def test_unmeasured_system_runs_unguarded(monkeypatch, capsys):
    monkeypatch.setattr(memory.sys, "platform", "win32")
    monkeypatch.setattr(memory, "_STARTED", [])
    memory.guard(1.0)
    assert "the run is not guarded" in capsys.readouterr().err


def test_guard_stops_a_run_over_its_limit(tmp_path):
    script = tmp_path / "hog.py"
    script.write_text(textwrap.dedent('''
        import time
        from multiprocessing import Pool

        import numpy as np

        from grism_postproc import memory


        def hog(_):
            a = np.ones(int(0.6 * 2 ** 30 / 8))      # 0.6 GB in each worker
            time.sleep(60)
            return float(a.sum())


        if __name__ == "__main__":
            memory.guard(0.5)
            with Pool(2) as pool:
                pool.map(hog, range(2))
    '''))
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 3 and "memory guard: run stopped" in run.stderr
