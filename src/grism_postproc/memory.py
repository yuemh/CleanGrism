"""Memory guard: stop a run before it exhausts the memory it may use.

Every stage starts the guard (guard), once per process. A background thread then checks every INTERVAL seconds:
1. the memory used by this process and all its descendants (the worker pools) against the limit ([run]
   max_memory_gb of the configuration, or LIMIT_FRACTION of the run's memory when it is 0);
2. the share of the run's memory still free against MIN_FREE, so that other programs' memory counts too.
When either is crossed it kills the descendants and ends the process with exit code 3 and a message, instead of
letting the machine, container or batch job run out of memory.
The run's memory is the machine's physical memory, or less when a Linux control group confines the run (containers,
and batch jobs of Slurm and similar schedulers): the smallest limit of its group and the groups above it
(memory.max of cgroup v2, memory.limit_in_bytes of v1). A group's free share is its limit minus its usage, not
counting inactive file cache (which the system reclaims first), over its limit.
Measurements:
- Linux: the process tree from /proc; each process's proportional memory (Pss in /proc/<pid>/smaps_rollup, so that
  pages that forked workers share with their parent count once), else its resident memory (/proc/<pid>/statm); free
  share: MemAvailable / MemTotal (/proc/meminfo), or a control group's free share when smaller.
- macOS: resident memory of the process tree from ps; free share: kern.memorystatus_level.
- Elsewhere (Windows and others): not measured; the guard says so once and the run goes on unguarded.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

INTERVAL = 2.0            # seconds between checks
LIMIT_FRACTION = 0.5      # default limit: this share of the run's memory
MIN_FREE = 0.10           # stop when less than this share of the run's memory is free
GB = 2 ** 30
ERRORS = (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError)   # failed measurements
_STARTED = []


def read(path):
    """Text of a small system file, or None when it cannot be read."""
    try:
        return Path(path).read_text()
    except OSError:
        return None


def physical():
    """Physical memory of the machine (bytes), or None where the system does not say."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def control_groups(root="/sys/fs/cgroup", own="/proc/self/cgroup"):
    """[(limit file, usage file, stat file, key of the inactive file cache in stat)] of this process's Linux control
    group and the groups above it, for the cgroup v2 and v1 memory controllers; [] outside Linux."""
    out = []
    for line in (read(own) or "").splitlines():
        if line.count(":") < 2:
            continue
        _, controllers, path = line.split(":", 2)
        if controllers == "":                                      # cgroup v2
            base, names = Path(root), ("memory.max", "memory.current", "memory.stat", "inactive_file")
        elif "memory" in controllers.split(","):                   # cgroup v1
            base = Path(root) / "memory"
            names = ("memory.limit_in_bytes", "memory.usage_in_bytes", "memory.stat", "total_inactive_file")
        else:
            continue
        group = base / path.lstrip("/")
        while True:
            out.append((group / names[0], group / names[1], group / names[2], names[3]))
            if group == base or base not in group.parents:
                break
            group = group.parent
    return out


def group_memory(groups, machine):
    """(smallest limit in bytes, smallest free share) over the control groups whose limit is below machine bytes;
    (None, None) without one."""
    limit, free = None, None
    for limit_file, usage_file, stat_file, inactive in groups:
        lim, use = read(limit_file), read(usage_file)
        if lim is None or use is None or lim.strip() == "max" or int(lim) >= machine:
            continue                                               # no file, or no limit
        stat = dict(line.split() for line in (read(stat_file) or "").splitlines() if len(line.split()) == 2)
        share = 1.0 - (int(use) - int(stat.get(inactive, 0))) / int(lim)
        limit = int(lim) if limit is None else min(limit, int(lim))
        free = share if free is None else min(free, share)
    return limit, free


def walk(root, children, size):
    """(sum of size(pid) over process root and its descendants, the descendants' ids); children: {ppid: [pid]}."""
    total, found, stack = 0, [], [root]
    while stack:
        pid = stack.pop()
        total += size(pid)
        found += children.get(pid, [])
        stack += children.get(pid, [])
    return total, found


def linux_tree(root, proc="/proc"):
    """(bytes used by process root and its descendants, the descendants' ids), from proc."""
    children = {}
    for name in os.listdir(proc):
        stat = read(f"{proc}/{name}/stat") if name.isdigit() else None
        if stat:                                                   # pid (command) state ppid ...
            children.setdefault(int(stat.rsplit(")", 1)[1].split()[1]), []).append(int(name))

    def size(pid):
        """Proportional memory (Pss) of a process, else its resident memory; 0 once it has ended."""
        for line in (read(f"{proc}/{pid}/smaps_rollup") or "").splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1]) * 1024
        statm = read(f"{proc}/{pid}/statm")
        return int(statm.split()[1]) * os.sysconf("SC_PAGE_SIZE") if statm else 0
    return walk(root, children, size)


def ps_tree(root):
    """(bytes resident in process root and its descendants, the descendants' ids), from ps."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, check=True).stdout
    children, rss = {}, {}
    for pid, ppid, kb in (tuple(int(v) for v in line.split()) for line in out.splitlines() if len(line.split()) == 3):
        children.setdefault(ppid, []).append(pid)
        rss[pid] = kb * 1024
    return walk(root, children, lambda pid: rss.get(pid, 0))


def machine_free(meminfo="/proc/meminfo"):
    """Share of the machine's memory still available."""
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True, check=True)
        return float(out.stdout) / 100
    text = read(meminfo)
    if text is None:
        raise OSError(f"cannot read {meminfo}")
    info = {line.split(":")[0]: float(line.split()[1]) for line in text.splitlines()}
    return info["MemAvailable"] / info["MemTotal"]


def measure(root, groups, machine):
    """(bytes used by process root and its descendants, their ids, free share of the run's memory)."""
    used, pids = linux_tree(root) if sys.platform.startswith("linux") else ps_tree(root)
    free, group_free = machine_free(), group_memory(groups, machine)[1]
    return used, pids, free if group_free is None else min(free, group_free)


def guard(limit_gb=0):
    """Start the memory guard of this process (once); limit_gb 0 means LIMIT_FRACTION of the run's memory."""
    if _STARTED:
        return
    _STARTED.append(True)
    root, machine = os.getpid(), physical()
    try:
        if machine is None or not (sys.platform.startswith("linux") or sys.platform == "darwin"):
            raise OSError(f"no memory measurement on {sys.platform}")
        groups = control_groups()
        measure(root, groups, machine)
    except ERRORS as exc:
        print(f"memory guard: memory cannot be measured here ({exc}); the run is not guarded", file=sys.stderr,
              flush=True)
        return
    limit = limit_gb * GB if limit_gb else LIMIT_FRACTION * min(machine, group_memory(groups, machine)[0] or machine)

    def watch():
        while True:
            time.sleep(INTERVAL)
            try:
                used, pids, free = measure(root, groups, machine)
            except ERRORS:                                         # e.g. a process ended while being read
                continue
            if used > limit or free < MIN_FREE:
                print(f"memory guard: run stopped, it used {used / GB:.1f} GB (limit {limit / GB:.1f} GB) and "
                      f"{free:.0%} of its memory was free (minimum {MIN_FREE:.0%})", file=sys.stderr, flush=True)
                for pid in pids:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                os._exit(3)
    threading.Thread(target=watch, daemon=True).start()
