#!/usr/bin/env python3
"""Evict the big model/pack files from page cache (posix_fadvise DONTNEED) so an
int8@1M boot pins into free RAM instead of spiking systemd-oomd. Run before the
engine starts. turbo4 boots fine without it; int8@1M needs it (oomd-killed twice
with warm cache). Stdlib only."""
import ctypes, os
libc = ctypes.CDLL("libc.so.6", use_errno=True)
roots = ["/home/jacob/models/qwen4-abli",
         "/home/jacob/Strata-data/packs/qwen4-orca-trunk40",
         "/home/jacob/Strata-data/mtp/orca-rt-q4_0-dvocab"]
n = 0
for root in roots:
    for dp, _, files in os.walk(root):
        for f in files:
            p = os.path.join(dp, f)
            try:
                if os.path.getsize(p) < 100 << 20:
                    continue
                fd = os.open(p, os.O_RDONLY)
                libc.posix_fadvise(fd, 0, 0, 4)  # POSIX_FADV_DONTNEED, whole file
                os.close(fd)
                n += 1
            except OSError:
                pass
print(f"evicted page cache for {n} large model files")
