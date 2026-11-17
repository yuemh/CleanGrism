"""The memory guard stops a run whose processes use more memory than its limit."""
import subprocess
import sys
import textwrap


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
