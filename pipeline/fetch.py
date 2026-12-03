"""Téléchargement parallèle par plages HTTP, avec reprise et progression.

Usage : python fetch.py URL DEST [--conns 32]
"""
import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

UA = {"User-Agent": "more-or-less-fetch/0.1 (educational word game)"}
CHUNK = 8 * 1024 * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("dest")
    ap.add_argument("--conns", type=int, default=32)
    a = ap.parse_args()

    size = int(requests.head(a.url, headers=UA, allow_redirects=True, timeout=30).headers["Content-Length"])
    part, state = a.dest + ".part", a.dest + ".done"
    if os.path.exists(a.dest) and os.path.getsize(a.dest) == size:
        print("déjà téléchargé")
        return
    done = set()
    if os.path.exists(part) and os.path.exists(state):
        done = {int(x) for x in open(state).read().split()}
    else:
        with open(part, "wb") as f:
            f.truncate(size)
        open(state, "w").close()
    chunks = [i for i in range(0, size, CHUNK) if i not in done]
    lock = threading.Lock()
    got = [len(done) * CHUNK, 0]
    t0 = time.time()

    def work(start):
        end = min(start + CHUNK, size) - 1
        for attempt in range(8):
            try:
                r = requests.get(a.url, headers={**UA, "Range": f"bytes={start}-{end}"}, timeout=60)
                r.raise_for_status()
                data = r.content
                if len(data) != end - start + 1:
                    raise IOError("plage incomplète")
                with lock:
                    with open(part, "r+b") as f:
                        f.seek(start)
                        f.write(data)
                    with open(state, "a") as s:
                        s.write(f"{start}\n")
                    got[0] += len(data)
                    got[1] += len(data)
                    rate = got[1] / max(time.time() - t0, 1e-6)
                    print(f"\r{100 * got[0] / size:5.1f}%  {got[0] / 1e6:7.0f}/{size / 1e6:.0f} Mo  "
                          f"{rate / 1e6:5.2f} Mo/s  reste ~{(size - got[0]) / max(rate, 1) / 60:4.1f} min ",
                          end="", flush=True)
                return
            except Exception as e:  # noqa: BLE001
                time.sleep(2 + attempt)
        print(f"\néchec définitif sur la plage {start}", file=sys.stderr)
        os._exit(1)

    with ThreadPoolExecutor(a.conns) as ex:
        list(ex.map(work, chunks))
    os.replace(part, a.dest)
    os.remove(state)
    print("\nterminé")


if __name__ == "__main__":
    main()
