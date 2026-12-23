#!/usr/bin/env python3
"""Master driver: (1) int8-merge/cvec env probes on vanilla, (2) sm_86 switch group
bisect + drop-one on the new engine, (3) WINDOW_MAX_T=32 + BwDeepSpec build/parity/battery.
House down at start, restored in the outermost finally. Receipts: master.log + per-phase JSONL."""
import base64, json, os, shutil, subprocess, sys, time
sys.path.insert(0, "/home/jacob/strata-aimd/tools_aimd")
import engine_ab_sampled_main1223 as M

TREE = "/home/jacob/strata-aimd"
R = f"{TREE}/docs/bench-results/2026-12-23-switch-bisect-w32"
os.makedirs(R, exist_ok=True)
M.R = R
VAN = "/home/jacob/strata-vanilla-1223/build-vanilla"
NEW_EXE = M.EXES["new0192"]
OLD_TG = {"tg4096prose": 220.5, "tg46080prose": 209.8}     # sampled battery means
NEW_TG = {"tg4096prose": 209.1, "tg46080prose": 200.7}
NEW_PP4096 = 5893.0
IMG_SRC = f"{TREE}/docs/bench-results/2026-12-20-kvr-midground-dflash2/probe.png"

DECODE6 = ["STRATA_HC_BF16TC", "STRATA_Q8_V70", "STRATA_DQ_FAST",
           "STRATA_VHEAD_BITPLANE", "STRATA_UC_SWZ", "STRATA_MMVQ_IL_86Q"]
PREFILL7 = ["STRATA_RTX30_Q4", "STRATA_KQP_CUDA", "STRATA_KQP_CUDA_FAST",
            "STRATA_K256_CPASYNC", "STRATA_PF_GEMM_W8A8", "STRATA_PA_I8_TR", "STRATA_ATTN_PF"]

def sh(cmd, cwd=TREE, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, **kw)

def house(action):
    r = sh(["bash", f"{TREE}/house.sh", action], timeout=400)
    print(f"[house {action}] rc={r.returncode}\n{r.stdout[-600:]}", flush=True)
    return r.returncode

def boot_arm(label, exe, env_over=None, lookup=None, reserve=None):
    """Pre-bake a base cfg (house knobs + overrides), point M at it, boot."""
    cfg = json.load(open(f"{TREE}/strata-qwen4-ud-iq4xs-hui.json"))
    cfg.setdefault("env", {}).update(env_over or {})
    a = cfg["args"]
    if lookup is not None:
        a[a.index("--lookup-max-t") + 1] = str(lookup)
    if reserve is not None:
        a[a.index("--vram-reserve-mib") + 1] = str(reserve)
    base = f"{R}/cfg-base-{label}.json"
    json.dump(cfg, open(base, "w"), indent=1)
    M.BASE_CFG = base
    M.EXES["old0180"] = exe            # boot slot; label carries the real identity
    proc, log, bs = M.boot("old0180", 32768, label)
    return proc, log, bs

def bisect_cases(log, label):
    jsonl = f"{R}/receipts-{label}.jsonl"
    M.case(log, jsonl, label, "warmup", "Reply with the single word: ready", 64)
    M.case(log, jsonl, label, "pp4096", M.filler(4096) + "\nReply with: OK", 64)
    for s in (1, 2):
        M.case(log, jsonl, label, f"tg4096prose-s{s}", M.filler(4096) + M.LONGTG, 4096)
    for s in (1, 2):
        M.case(log, jsonl, label, f"tg46080prose-s{s}", M.filler(46080) + M.LONGTG, 4096)
    M.case(log, jsonl, label, "tg46080code-s1", M.filler(46080) + M.CODETG, 4096)
    return jsonl

def means(jsonl):
    out = {}
    for line in open(jsonl):
        r = json.loads(line)
        tag = r["tag"]
        for base in ("tg4096prose", "tg46080prose", "tg46080code", "pp4096"):
            if tag.startswith(base):
                v = r.get("tg") if base != "pp4096" else r.get("pp")
                if v: out.setdefault(base, []).append(v)
    return {k: sum(v)/len(v) for k, v in out.items()}

def phase1_env_probes():
    print("===== PHASE 1: vanilla int8-merge + cvec env probes =====", flush=True)
    res = {}
    for test, envs in (("qsa_merge_daily_parity", [{}, {"STRATA_ATTN_PF": "0"}, {"STRATA_SM86_PERF": "0"}]),
                       ("cvec_parity", [{}, {"STRATA_SM86_PERF": "0"}])):
        for env_over in envs:
            env = dict(os.environ); env.pop("PYTHONPATH", None); env.update(env_over)
            tag = f"{test}-{'_'.join(f'{k}={v}' for k,v in env_over.items()) or 'default'}"
            r = subprocess.run([f"{VAN}/{test}"], capture_output=True, text=True, env=env, timeout=600)
            tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
            res[tag] = {"rc": r.returncode, "tail": tail}
            print(f"[{tag}] rc={r.returncode} :: {' | '.join(tail)}", flush=True)
    json.dump(res, open(f"{R}/phase1-env-probes.json", "w"), indent=1)

def phase2_bisect():
    print("===== PHASE 2: group bisect + drop-one =====", flush=True)
    groups = {"decode6off": {k: "0" for k in DECODE6}, "prefill7off": {k: "0" for k in PREFILL7}}
    gm = {}
    for label, env_over in groups.items():
        proc, log, bs = boot_arm(label, NEW_EXE, env_over)
        try:
            gm[label] = means(bisect_cases(log, label))
        finally:
            M.stop(proc)
        print(f"[group {label}] {gm[label]}", flush=True)
    # guilty = OFF lifts prose tg >=3% over the new baseline
    guilty = []
    for label, members in (("decode6off", DECODE6), ("prefill7off", PREFILL7)):
        lift = sum(gm[label].get(b, 0)/NEW_TG[b] - 1 for b in OLD_TG) / 2
        print(f"[group {label}] mean prose lift vs new baseline: {lift*100:+.1f}%", flush=True)
        if lift >= 0.03:
            guilty.extend(members)
    if not guilty:                      # neither group alone explains it: drop-one all 13
        guilty = DECODE6 + PREFILL7
    dm = {}
    for sw in guilty:
        label = "off-" + sw.replace("STRATA_", "").lower()
        proc, log, bs = boot_arm(label, NEW_EXE, {sw: "0"})
        try:
            dm[sw] = means(bisect_cases(log, label))
        finally:
            M.stop(proc)
        prose_lift = sum(dm[sw].get(b, 0)/NEW_TG[b] - 1 for b in OLD_TG) / 2
        pp_delta = dm[sw].get("pp4096", 0)/NEW_PP4096 - 1
        print(f"[drop-one {sw}] prose lift {prose_lift*100:+.1f}%  pp4096 {pp_delta*100:+.1f}%", flush=True)
    json.dump({"groups": gm, "drop_one": dm, "guilty_tested": guilty},
              open(f"{R}/phase2-bisect.json", "w"), indent=1)

def phase3_w32():
    print("===== PHASE 3: WINDOW_MAX_T=32 + BwDeepSpec =====", flush=True)
    B = f"{TREE}/build-w32"
    cfg_cmd = ["cmake", "-S", "engine", "-B", B, "-G", "Ninja",
               "-DCMAKE_MAKE_PROGRAM=/home/jacob/strata-tq-port/.venv/bin/ninja",
               "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
               "-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc", "-DCMAKE_CUDA_ARCHITECTURES=86",
               "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache", "-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache",
               "-DCMAKE_C_COMPILER_LAUNCHER=ccache", "-DSTRATA_GEOMETRY=q4_lite",
               "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_Q4S=ON", "-DSTRATA_Q6K_EXPERTS=ON",
               "-DSTRATA_OWN_CPU_QUANT=ON", "-DSTRATA_BUILD_INKLING=ON", "-DSTRATA_BUILD_INKLING2=ON",
               "-DSTRATA_AMD_COMMUNITY_TUNING=ON", "-DSTRATA_WINDOW_MAX_T=32",
               "-DSTRATA_BUILD_TESTS=ON", "-DSTRATA_PORTABLE=OFF", "-DSTRATA_WERROR=OFF"]
    r = sh(cfg_cmd, timeout=600)
    print(f"[w32 configure] rc={r.returncode} {r.stdout[-200:]}", flush=True)
    if r.returncode != 0:
        print(r.stderr[-800:], flush=True); return
    r = sh(["cmake", "--build", B, "--target", "strata", "kv_turbo_parity", "qsa_prompt_attn_parity",
            "rope_parity", "gdn_state16_parity", "draft_policy_test", "-j32"], timeout=3600)
    open(f"{R}/w32-build.log", "w").write(r.stdout + r.stderr)
    print(f"[w32 build] rc={r.returncode}", flush=True)
    if r.returncode != 0 or not os.path.exists(f"{B}/strata"):
        print(r.stderr[-800:] if r.stderr else "no binary", flush=True); return
    v = sh([f"{B}/strata", "--version"])
    print(f"[w32 version] {v.stdout.strip()}", flush=True)
    r = sh(["ctest", "-R", "kv_turbo_parity|qsa_prompt_attn_parity|rope_parity|gdn_state16_parity|draft_policy_test",
            "--output-on-failure"], timeout=1200, cwd=B)
    open(f"{R}/w32-parity.log", "w").write(r.stdout + r.stderr)
    print(f"[w32 parity] rc={r.returncode}\n{r.stdout[-500:]}", flush=True)
    # battery: dflash2 + lookup 16 (clamp should lift: kVerifyMaxT=32 >= 17, BwDeepSpec default-on)
    exe = f"{B}/strata"
    img = base64.b64encode(open(IMG_SRC, "rb").read()).decode()
    ok = False
    try:
        proc, log, bs = boot_arm("w32-l16", exe, None, lookup=16)
        try:
            lg = open(log, errors="replace").read()
            for ln in lg.splitlines():
                if any(s in ln for s in ("clamped", "windows up to", "speed switches", "BwDeepSpec", "deep spec", "expert cache")):
                    print("[w32 boot] " + ln[:180], flush=True)
            M.cases(log, f"{R}/receipts-w32-l16.jsonl", "w32-l16", 1, img)
            ok = True
        finally:
            M.stop(proc)
    except Exception as e:
        print(f"[w32 first attempt failed: {e}]", flush=True)
    if not ok:
        print("[w32] retry with reserve 768", flush=True)
        proc, log, bs = boot_arm("w32-l16-r768", exe, None, lookup=16, reserve=768)
        try:
            M.cases(log, f"{R}/receipts-w32-l16.jsonl", "w32-l16", 1, img)
        finally:
            M.stop(proc)

if __name__ == "__main__":
    t0 = time.time()
    try:
        house("stop")
        try:
            phase1_env_probes()
        except Exception as e:
            print(f"PHASE1 FAILED: {e}", flush=True)
        try:
            phase2_bisect()
        except Exception as e:
            print(f"PHASE2 FAILED: {e}", flush=True)
        try:
            phase3_w32()
        except Exception as e:
            print(f"PHASE3 FAILED: {e}", flush=True)
    finally:
        house("up")
        h = sh(["curl", "-s", "-m", "5", "http://127.0.0.1:9000/health"])
        print(f"[final health] {h.stdout[:200]}", flush=True)
        print(f"MASTER DONE in {(time.time()-t0)/60:.1f} min", flush=True)
