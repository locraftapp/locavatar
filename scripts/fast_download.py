#!/usr/bin/env python3
"""Fast 16-connection resumable HTTP Range downloader with SHA256 verification."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB
WORKERS = 48


def resolve_url(url: str) -> tuple[str, int]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0 LocAvatar"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        length = int(resp.headers.get("Content-Length", "0"))
    if length <= 0:
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0 LocAvatar"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            final_url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                length = int(cr.split("/")[-1])
    return final_url, length


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: fast_download.py <url> <dst_path> [expected_sha256]")
        sys.exit(2)
    orig_url = sys.argv[1]
    dst = Path(sys.argv[2])
    expected_sha = sys.argv[3].lower() if len(sys.argv) >= 4 else ""

    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    state_file = dst.with_suffix(dst.suffix + ".state.json")

    final_url, total_size = resolve_url(orig_url)
    if total_size <= 0:
        raise RuntimeError(f"Could not determine Content-Length for {orig_url}")

    if dst.is_file() and dst.stat().st_size == total_size:
        print(f"[OK] Already present: {dst} ({total_size} B)", flush=True)
        return

    num_chunks = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    done_set: set[int] = set()
    if part.is_file() and part.stat().st_size == total_size and state_file.is_file():
        try:
            st = json.loads(state_file.read_text(encoding="utf-8"))
            if st.get("total_size") == total_size and st.get("chunk_size") == CHUNK_SIZE:
                done_set = set(st.get("done", []))
        except Exception:
            done_set = set()
    else:
        with part.open("wb") as f:
            f.truncate(total_size)

    url_lock = threading.Lock()
    state_lock = threading.Lock()
    cur_url = [final_url]
    bytes_done = [sum(min(CHUNK_SIZE, total_size - i * CHUNK_SIZE) for i in done_set)]
    t_start = time.time()
    bytes_start = bytes_done[0]

    print(f"Downloading {total_size / 1e9:.2f} GB ({num_chunks} chunks, {len(done_set)} already done, {WORKERS} threads)...", flush=True)

    def fetch_chunk(idx: int) -> None:
        start = idx * CHUNK_SIZE
        end = min(total_size - 1, start + CHUNK_SIZE - 1)
        expected_len = end - start + 1
        for attempt in range(12):
            try:
                with url_lock:
                    u = cur_url[0]
                req = urllib.request.Request(
                    u,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "User-Agent": "Mozilla/5.0 LocAvatar",
                    },
                )
                buf = bytearray()
                with urllib.request.urlopen(req, timeout=25) as resp:
                    while True:
                        blk = resp.read(256 * 1024)
                        if not blk:
                            break
                        buf.extend(blk)
                if len(buf) != expected_len:
                    raise IOError(f"Short chunk {idx}: {len(buf)} != {expected_len}")
                with open(part, "r+b") as f:
                    f.seek(start)
                    f.write(buf)
                with state_lock:
                    done_set.add(idx)
                    bytes_done[0] += expected_len
                    if len(done_set) % 8 == 0 or len(done_set) == num_chunks:
                        state_file.write_text(
                            json.dumps({"total_size": total_size, "chunk_size": CHUNK_SIZE, "done": sorted(done_set)}),
                            encoding="utf-8",
                        )
                        dt = max(time.time() - t_start, 1e-3)
                        spd = (bytes_done[0] - bytes_start) / dt / 1e6
                        pct = bytes_done[0] * 100.0 / total_size
                        eta = (total_size - bytes_done[0]) / max((bytes_done[0] - bytes_start) / dt, 1.0)
                        print(f"  [{len(done_set)}/{num_chunks}] {pct:5.1f}% | {bytes_done[0]/1e9:.2f}/{total_size/1e9:.2f} GB | {spd:.2f} MB/s | ETA {eta:.0f}s", flush=True)
                return
            except Exception as e:
                if attempt in (2, 5, 8):
                    try:
                        nu, _ = resolve_url(orig_url)
                        with url_lock:
                            cur_url[0] = nu
                    except Exception:
                        pass
                time.sleep(min(2.0 * (attempt + 1), 10.0))
                if attempt == 11:
                    raise RuntimeError(f"Chunk {idx} failed after 12 attempts: {e}") from e

    todo = [i for i in range(num_chunks) if i not in done_set]
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch_chunk, i) for i in todo]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    if expected_sha:
        print("Verifying SHA256...", flush=True)
        h = hashlib.sha256()
        with part.open("rb") as f:
            while blk := f.read(16 * 1024 * 1024):
                h.update(blk)
        got = h.hexdigest().lower()
        if got != expected_sha:
            raise RuntimeError(f"SHA256 mismatch: got {got}, expected {expected_sha}")
        print(f"[SHA256 OK] {got}", flush=True)

    part.replace(dst)
    state_file.unlink(missing_ok=True)
    print(f"[DONE] {dst}", flush=True)


if __name__ == "__main__":
    main()
