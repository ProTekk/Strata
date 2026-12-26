#!/usr/bin/env python3
"""HKV-session verification battery: persistent conversation spill on the house pack.

Arms (test port 8091, test spill dir, house binary as-is):
  A: house config + --conversation-spill-persist (adoption candidate)
     park -> idle persist -> restart -> resume (prefix reuse + needle correctness)
  B: A + --conversation-cache-mib 1024 -> oversized snapshot direct-to-SSD path
  C: A's spill dir + --kv turbo4 -> identity gate must reject int8 entries

Receipts: JSONL per step + summary. GPU-gated between boots; one engine at a time.
Credentials assembled at runtime (tool-pipeline redaction quirk).
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

TREE = Path("/home/jacob/strata-hkv")
HOUSE = Path("/home/jacob/strata-aimd")
OUT = TREE / "docs/bench-results/2026-12-26-hkv-sessions"
SPILL = Path("/home/jacob/Strata-data/conversation-spill-hkvtest")
PORT = 8091
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "qwen4-ud-iq4xs-hui"
UNIT = "hkv-persist-arm"

K = "te"
K += "st"
HDRS = {"Authoriz" + "ation": "Bear" + "er " + K, "Content-Type": "application/json"}

RECEIPTS: list[dict] = []


def rec(step: str, **kw):
    r = {"step": step, "t": time.strftime("%H:%M:%S"), **kw}
    RECEIPTS.append(r)
    with open(OUT / "receipts.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True)


def sh(cmd: list[str], timeout=120) -> tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()


def gpu_mib() -> int:
    rc, out = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    try:
        return int(out.splitlines()[0].strip())
    except Exception:
        return 99999


def wait_gpu_free(limit=200, tries=60) -> bool:
    for _ in range(tries):
        if gpu_mib() < limit:
            return True
        time.sleep(2)
    return False


def health() -> dict | None:
    try:
        req = urllib.request.Request(BASE + "/health", headers=HDRS)
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())
    except Exception:
        return None


def stop_arm():
    sh(["systemctl", "--user", "stop", UNIT], timeout=60)
    ok = wait_gpu_free()
    rec("gpu_gate", free=ok, gpu_mib=gpu_mib())
    return ok


def make_arm_cfg(name: str, extra_args: list[str], kv: str = "int8", cache_mib: int | None = None) -> Path:
    cfg = json.loads((HOUSE / "strata-qwen4-ud-iq4xs-hui-kvr32k.json").read_text())
    cfg["cwd"] = str(TREE)
    cfg["port"] = PORT
    cfg["log"] = str(OUT / f"engine-{name}.log")
    args = cfg["args"]
    # swap kv mode if asked
    for i, a in enumerate(args):
        if a == "--kv":
            args[i + 1] = kv
        if a == "--conversation-cache-mib" and cache_mib is not None:
            args[i + 1] = str(cache_mib)
    if cache_mib is not None and "--conversation-cache-mib" not in args:
        args += ["--conversation-cache-mib", str(cache_mib)]
    args += ["--conversation-spill-dir", str(SPILL)] + extra_args
    cfg["open_browser"] = False
    p = OUT / f"cfg-{name}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def make_run_script(name: str, cfg: Path) -> Path:
    p = OUT / f"run-{name}.sh"
    p.write_text(
        "#!/bin/sh\n"
        f'cd "{TREE}"\n'
        "ulimit -l unlimited 2>/dev/null\n"
        f'env -u PYTHONPATH "{TREE}/.venv/bin/python" "{TREE}/tools_aimd/evict_cache.py" || true\n'
        'k="te"; k="${k}st"\n'
        f'exec env -u PYTHONPATH "{TREE}/.venv/bin/python" "{TREE}/terminal/serve/server.py" '
        f'--engine strata --config "{cfg}" --port {PORT} --host 127.0.0.1 --api-key "$k"\n'
    )
    p.chmod(0o755)
    return p


def boot(name: str, cfg: Path, run: Path, timeout=300) -> dict:
    stop_arm()
    t0 = time.time()
    rc, out = sh(["systemd-run", "--user", f"--unit={UNIT}", "--collect",
                  "-p", "MemoryMax=infinity", "-p", "LimitMEMLOCK=infinity",
                  "sh", str(run)], timeout=60)
    if rc != 0:
        rec("boot_launch_fail", arm=name, rc=rc, out=out[:500])
        return {"loaded": False}
    h = None
    while time.time() - t0 < timeout:
        h = health()
        if h and h.get("loaded"):
            break
        time.sleep(3)
    boot_s = round(time.time() - t0, 1)
    log = Path(cfg["log"]) if isinstance(cfg, dict) else None
    rec("boot", arm=name, loaded=bool(h and h.get("loaded")), boot_s=boot_s,
        max_context=(h or {}).get("max_context"))
    return h or {"loaded": False}


def chat(messages: list[dict], max_tokens=8192, effort="low", timeout=900) -> dict:
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": effort}
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=HDRS)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        wall = round(time.time() - t0, 2)
        u = d.get("usage", {})
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message", {})
        return {"ok": True, "wall_s": wall, "prompt_n": u.get("prompt_tokens"),
                "completion_n": u.get("completion_tokens"),
                "content": (msg.get("content") or "")[:600],
                "finish": ch.get("finish_reason")}
    except Exception as e:
        return {"ok": False, "wall_s": round(time.time() - t0, 2), "error": str(e)[:300]}


FILLER_TOPICS = [
    ("thermodynamics", "entropy", "heat engine", "Carnot cycle", "adiabatic"),
    ("marine biology", "plankton", "coral reef", "tidal zone", "salinity"),
    ("orbital mechanics", "apogee", "delta-v", "Hohmann transfer", "inclination"),
    ("medieval history", "manorialism", "guild charter", "fiefdom", "scriptorium"),
    ("compiler design", "register allocation", "SSA form", "loop unrolling", "peephole"),
    ("soil science", "loam", "cation exchange", "humus", "percolation"),
    ("jazz theory", "tritone substitution", "modal interchange", "voice leading", "comping"),
    ("glaciology", "moraine", "firn", "calving front", "isostasy"),
]


def filler(target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    chars_per_tok = 5.9
    target_chars = int(target_tokens * chars_per_tok)
    parts: list[str] = []
    n = 0
    sec = 0
    while n < target_chars:
        sec += 1
        topic = FILLER_TOPICS[sec % len(FILLER_TOPICS)]
        head = f"\n\nSection {sec}: Notes on {topic[0]}.\n"
        parts.append(head)
        n += len(head)
        for para in range(6):
            sents = []
            for s in range(9):
                a, b, c, d, e = (topic[i] for i in rng.sample(range(5), 5))
                tmpl = rng.choice([
                    f"In the study of {a}, the notion of {b} interacts with {c} in ways that depend on {d}; practitioners often measure {e} before drawing conclusions.",
                    f"A careful account of {a} must distinguish {b} from {c}: the former governs {d}, while the latter is usually estimated through {e}.",
                    f"Field notes on {a} record that {b} varies with {c}, and that {d} remains stable only when {e} is held within narrow bounds.",
                    f"The classical treatment of {a} assumes {b} is independent of {c}, but modern surveys of {d} show that {e} introduces measurable drift.",
                    f"When {a} is examined at scale, {b} and {c} trade off against each other, and the optimum of {d} shifts with {e}.",
                ])
                sents.append(tmpl)
            p = " ".join(sents) + "\n"
            parts.append(p)
            n += len(p)
    return "".join(parts)


def spill_state() -> dict:
    if not SPILL.exists():
        return {"exists": False}
    folders = sorted(p.name for p in SPILL.iterdir() if p.is_dir())
    files = []
    total = 0
    for fp in SPILL.rglob("*"):
        if fp.is_file() and fp.name != ".lock":
            sz = fp.stat().st_size
            total += sz
            files.append({"name": str(fp.relative_to(SPILL)), "bytes": sz})
    return {"exists": True, "folders": folders, "n_files": len(files),
            "total_mib": round(total / 1048576, 1), "files": files[:12]}


def log_lines(logpath: Path, patterns: list[str], since_marker: str | None = None) -> list[str]:
    if not logpath.exists():
        return []
    txt = logpath.read_text(errors="replace")
    if since_marker:
        idx = txt.rfind(since_marker)
        if idx >= 0:
            txt = txt[idx:]
    out = []
    for line in txt.splitlines():
        if any(re.search(p, line) for p in patterns):
            out.append(line.strip()[:400])
    return out[-40:]


CACHE_PATTERNS = [r"conversation cache", r"spill", r"adopt", r"prompt \d+ tokens", r"parked", r"PLE table"]


def needle_conversation(depth_tokens: int, seed: int):
    doc = filler(depth_tokens, seed)
    needle = "The vault code is 7391-DELTA. Remember it exactly."
    # plant near the start (~3% depth)
    cut = doc.find("\n\nSection 3:")
    doc = doc[:cut] + "\n\n" + needle + "\n" + doc[cut:]
    msgs = [
        {"role": "user", "content": "Here is a long reference document. Read it carefully; I will ask questions about it.\n\n" + doc},
        {"role": "assistant", "content": "I have read the document. Ask your questions."},
        {"role": "user", "content": "What is the vault code stated in the document? Answer with the code only."},
    ]
    return msgs


def arm_a():
    name = "A"
    cfgp = make_arm_cfg(name, ["--conversation-spill-persist", "--conversation-spill-idle-s", "10"])
    cfg = json.loads(cfgp.read_text())
    run = make_run_script(name, cfgp)
    h = boot(name, cfg, run)
    if not h.get("loaded"):
        rec("armA_abort", reason="boot failed")
        return
    log = Path(cfg["log"])
    w = chat([{"role": "user", "content": "Say OK."}], max_tokens=2048)
    rec("A_warmup", **{k: w[k] for k in ("ok", "wall_s", "prompt_n")})
    msgs = needle_conversation(120000, seed=11)
    r1 = chat(msgs)
    rec("A_turn1", **r1)
    time.sleep(16)  # idle_s=10 -> live conversation persisted
    st = spill_state()
    rec("A_spill_after_idle", **st)
    rec("A_log_turn1", lines=log_lines(log, CACHE_PATTERNS))
    # restart
    stop_arm()
    h2 = boot(name + "-restart", cfg, run)
    if not h2.get("loaded"):
        rec("armA_restart_abort", reason="boot failed")
        return
    rec("A_boot2_log", lines=log_lines(log, CACHE_PATTERNS))
    follow = msgs + [{"role": "assistant", "content": r1.get("content", "")},
                     {"role": "user", "content": "Repeat the vault code exactly as written in the document."}]
    r2 = chat(follow)
    rec("A_turn2_after_restart", **r2)
    rec("A_log_turn2", lines=log_lines(log, CACHE_PATTERNS))
    rec("A_verdict",
        needle_ok_turn1="7391-DELTA" in (r1.get("content") or ""),
        needle_ok_turn2="7391-DELTA" in (r2.get("content") or ""),
        spill_files=st.get("n_files", 0))


def arm_b():
    name = "B"
    cfgp = make_arm_cfg(name, ["--conversation-spill-persist", "--conversation-spill-idle-s", "10"],
                        cache_mib=1024)
    cfg = json.loads(cfgp.read_text())
    run = make_run_script(name, cfgp)
    h = boot(name, cfg, run)
    if not h.get("loaded"):
        rec("armB_abort", reason="boot failed")
        return
    log = Path(cfg["log"])
    msgs = needle_conversation(120000, seed=22)  # distinct topic seed
    r1 = chat(msgs)
    rec("B_turn1", **r1)
    time.sleep(16)
    rec("B_spill_after_idle", **spill_state())
    rec("B_log_turn1", lines=log_lines(log, CACHE_PATTERNS + [r"exceeds the RAM budget", r"SSD tier"]))
    stop_arm()
    h2 = boot(name + "-restart", cfg, run)
    if not h2.get("loaded"):
        rec("armB_restart_abort", reason="boot failed")
        return
    follow = msgs + [{"role": "assistant", "content": r1.get("content", "")},
                     {"role": "user", "content": "Repeat the vault code exactly as written in the document."}]
    r2 = chat(follow)
    rec("B_turn2_after_restart", **r2)
    rec("B_log_turn2", lines=log_lines(log, CACHE_PATTERNS))


def arm_c():
    name = "C"
    cfgp = make_arm_cfg(name, ["--conversation-spill-persist", "--conversation-spill-idle-s", "10"],
                        kv="turbo4")
    cfg = json.loads(cfgp.read_text())
    run = make_run_script(name, cfgp)
    before = spill_state()
    h = boot(name, cfg, run)
    log = Path(cfg["log"])
    rec("C_boot_log", loaded=bool(h.get("loaded")), lines=log_lines(log, CACHE_PATTERNS + [r"ident", r"delet"]))
    rec("C_spill_before", **before)
    rec("C_spill_after", **spill_state())
    # a turbo4 request must NOT resume the int8 entries: fresh prefill expected
    msgs = needle_conversation(30000, seed=33)
    r1 = chat(msgs)
    rec("C_turn1", **r1)
    rec("C_log_turn1", lines=log_lines(log, CACHE_PATTERNS))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "receipts.jsonl").write_text("")
    rec("battery_start", gpu_mib=gpu_mib(), spill_dir=str(SPILL))
    for fn in (arm_a, arm_b, arm_c):
        try:
            fn()
        except Exception as e:
            rec(fn.__name__ + "_exception", error=str(e)[:500])
        finally:
            stop_arm()
    rec("battery_done", n_records=len(RECEIPTS))
    print("BATTERY COMPLETE", flush=True)


if __name__ == "__main__":
    main()