"""Memory guard: stop a run before it exhausts the machine's memory.

Every stage starts the guard (guard), once per process. A background thread then checks every INTERVAL seconds:
1. the resident memory of this process and all its descendants (the worker pools), summed from ps, against the limit
   ([run] max_memory_gb of the configuration, or LIMIT_FRACTION of the physical memory when it is 0);
2. the share of the machine's memory still available (kern.memorystatus_level on macOS, MemAvailable / MemTotal on
   Linux) against MIN_FREE, so that other programs' memory counts too.
When either is crossed it kills the descendants and ends the process with exit code 3 and a message, instead of
letting the machine run out of memory.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time

INTERVAL = 2.0            # seconds between checks
LIMIT_FRACTION = 0.5      # default limit: this share of the physical memory
MIN_FREE = 0.10           # stop when less than this share of the machine's memory is available
_STARTED = []


def physical_gb():
    """Physical memory of the machine (GB)."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def tree(root):
    """(resident memory in GB of process root and all its descendants, the descendants' process ids), from ps."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    rows = [tuple(int(v) for v in line.split()) for line in out.splitlines() if len(line.split()) == 3]
    children, rss = {}, {}
    for pid, ppid, kb in rows:
        children.setdefault(ppid, []).append(pid)
        rss[pid] = kb
    total, found, stack = 0, [], [root]
    while stack:
        pid = stack.pop()
        total += rss.get(pid, 0)
        found += children.get(pid, [])
        stack += children.get(pid, [])
    return total / 2 ** 20, found


def available():
    """Share of the machine's memory still available, or None where it cannot be read."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout
            return float(out) / 100
        with open("/proc/meminfo") as f:
            info = {line.split(":")[0]: float(line.split()[1]) for line in f}
        return info["MemAvailable"] / info["MemTotal"]
    except (OSError, ValueError, KeyError):
        return None


def guard(limit_gb=0):
    """Start the memory guard of this process (once); limit_gb 0 means LIMIT_FRACTION of the physical memory."""
    if _STARTED:
        return
    limit = limit_gb or LIMIT_FRACTION * physical_gb()
    root = os.getpid()

    def watch():
        while True:
            used, pids = tree(root)
            free = available()
            if used > limit or (free is not None and free < MIN_FREE):
                print(f"memory guard: run stopped, it used {used:.1f} GB (limit {limit:.1f} GB) and the machine had "
                      f"{'unknown' if free is None else f'{free:.0%}'} of its memory free (minimum {MIN_FREE:.0%})",
                      file=sys.stderr, flush=True)
                for pid in pids:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                os._exit(3)
            time.sleep(INTERVAL)
    threading.Thread(target=watch, daemon=True).start()
    _STARTED.append(limit)
