#!/usr/bin/env python3
"""Task 8 piece 3 engine gate: STRATA_TURBO_FUSE_ROT=0 vs 1, TG at depth on the daily config.
tg@46080 x2 per boot (256 tok, temp 0, thinking off), reply sha + draft counters, 2 rounds
alternating, needle 6/6 on the fused arm (round 1). Run under systemd-run --user --scope."""
import argparse, hashlib, json, os, subprocess, time, urllib.request
from pathlib import Path
ROOT = Path("/home/jacob/strata-tq-port")
R = ROOT / "bench/results/2026-11-11-tq-opt"
PY = ROOT / ".venv/bin/python"
DAILY = ROOT / "strata-ud-iq4_xs-abliterated-turbo4.json"
PORT = 8090
PARA = ("The lighthouse keeper recorded the weather each hour: wind from the northwest, "
        "sea moderate, visibility good. ")
PROMPT = PARA * (46080 // 22 + 2) + "\n\nSummarize the pattern in these records in two sentences."
def make_cfg(tag, val):
    cfg = json.loads(DAILY.read_text())
    cfg["exe"] = str(ROOT / "build-parity/strata")
    cfg.pop("vision", None)
    cfg.setdefault("env", {})["STRATA_TURBO_FUSE_ROT"] = val
    cfg["model_name"] = f"tgfuse-{tag}"
    cfg["log"] = str(R / f"server-tgfuse-{tag}.log")
    cfg["port"] = PORT
    p = R / f"cfg-tgfuse-{tag}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p
def post(payload, timeout=1800.0):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
def drain(timeout=240):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        out = subprocess.run(["pgrep", "-f", f"server[.]py.*{PORT}|strata --serv[e]|strata-visio[n]"],
                             capture_output=True, text=True).stdout.strip()
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        if not out and used.isdigit() and int(used) < 1000:
            return True
        time.sleep(3)
    return False
def one_boot(cfg, tag, rnd, needle):
    proc = subprocess.Popen([str(PY), str(ROOT / "serve/server.py"), "--engine", "strata",
                             "--config", str(cfg), "--port", str(PORT)], cwd=str(ROOT),
                            env=dict(os.environ, STRATA_ENGINE_NICE="0"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    rows = []
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 900:
            if proc.poll() is not None:
                raise RuntimeError(f"boot failed rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(2)
        else:
            raise TimeoutError("boot timeout")
        post({"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8,
              "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        tgs, shas, drafts = [], [], []
        for i in range(2):
            r = post({"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 256,
                      "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
            t = r.get("timings", {})
            tgs.append(t.get("predicted_per_second"))
            drafts.append([t.get("draft_n"), t.get("draft_n_accepted")])
            txt = (r.get("choices") or [{}])[0].get("message", {}).get("content")
            shas.append(hashlib.sha256((txt or "").encode()).hexdigest()[:16])
        rows.append({"tag": tag, "round": rnd, "case": "tg@46080", "tg": tgs, "drafts": drafts, "text_sha": shas})
        print(f"{tag} r{rnd}: tg {tgs} drafts {drafts} sha {shas}", flush=True)
        # shallow warm decode: the 4K prompt is a prefix of the 46K one (cached), so this is the
        # launch-bound regime where the fused rotation's ~24 fewer launches/token should show most
        r = post({"messages": [{"role": "user", "content": PARA * (4096 // 22 + 2) + "\n\nSummarize the pattern in these records in two sentences."}],
                  "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = r.get("timings", {})
        txt = (r.get("choices") or [{}])[0].get("message", {}).get("content")
        rows.append({"tag": tag, "round": rnd, "case": "tg@4096", "tg": [t.get("predicted_per_second")],
                     "prompt_n": t.get("prompt_n"),
                     "drafts": [[t.get("draft_n"), t.get("draft_n_accepted")]],
                     "text_sha": [hashlib.sha256((txt or "").encode()).hexdigest()[:16]]})
        print(f"{tag} r{rnd}: tg@4096 {rows[-1]['tg']} prompt_n {rows[-1]['prompt_n']}", flush=True)
        if needle:
            for length in ("32k", "128k"):
                nr = subprocess.run([str(PY), str(ROOT / "tools/needle_bench.py"), "--lengths", length,
                                     "--depths", "10,50,90", "--url", f"http://127.0.0.1:{PORT}"],
                                    capture_output=True, text=True, timeout=7200)
                rows.append({"tag": tag, "round": rnd, "case": f"needle@{length}",
                             "needle": nr.stdout.strip().splitlines()})
                print(f"{tag} r{rnd}: needle@{length} done", flush=True)
        return rows
    finally:
        proc.terminate()
        try:
            proc.wait(90)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        drain()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = [("fuse0", make_cfg("fuse0", "0"), False), ("fuse1", make_cfg("fuse1", "1"), True)]
    out = Path(a.out).resolve()
    assert drain(), "drain failed"
    with open(out, "a") as f:
        for r in range(1, a.rounds + 1):
            order = arms if r % 2 else list(reversed(arms))
            for tag, cfg, needle in order:
                for row in one_boot(cfg, tag, r, needle and r == 1):
                    f.write(json.dumps(row) + "\n"); f.flush()
    rows = [json.loads(l) for l in open(out)]
    print("\n=== summary ===")
    for tag, _, _ in arms:
        for case in ("tg@46080", "tg@4096"):
            mine = [x for x in rows if x["tag"] == tag and x["case"] == case]
            tgs = [t for x in mine for t in x["tg"] if t]
            if tgs:
                print(f"{tag} {case}: mean {sum(tgs)/len(tgs):.2f} vals {[round(t,1) for t in tgs]}")
        mine = [x for x in rows if x["tag"] == tag and x["case"] == "tg@46080"]
        print(f"{tag}: sha {sorted({s for x in mine for s in x['text_sha']})} drafts {[x['drafts'] for x in mine]}")
if __name__ == "__main__":
    main()