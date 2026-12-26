#!/usr/bin/env python3
"""Reasoning-strip re-run with a padded conversation (>spill-worth threshold)."""
import accuracy_battery as A

A.clear_spill()
if not A.boot("rs2-warm"):
    raise SystemExit("boot failed")
doc = A.filler(3000, 5)
msgs = [{"role": "user", "content": "Document:\n\n" + doc +
         "\n\nAlso note: the project codename is BLUEHERON and the deadline is March 14. "
         "Confirm you understand the document and these two facts, then explain your reasoning briefly."}]
r1 = A.chat(msgs, max_tokens=4096, effort="low")
A.rec("rs2_warm", ok=r1["ok"], prompt_n=r1.get("prompt_n"), has_reasoning=bool(r1.get("reasoning")))
sp = A.wait_spill(r1.get("prompt_n") or 3000)
A.rec("rs2_spill", **(sp or {"none": True}))
if sp:
    if not A.boot("rs2-rest"):
        raise SystemExit("rest boot failed")
    follow = msgs + [{"role": "assistant", "content": r1.get("content", "")},
                     {"role": "user", "content": "What is the project codename and deadline? Answer directly."}]
    r2 = A.chat(follow, max_tokens=2048, effort="off")
    c = r2.get("content", ""); ru = A.last_reuse()
    A.rec("rs2_restored", ok=r2["ok"], prompt_n=r2.get("prompt_n"), wall_s=r2.get("wall_s"),
          reused=ru["reused"], VALID_RESUME=ru["reused"] > 0,
          codename_ok="BLUEHERON" in c, deadline_ok="March 14" in c, content=c[:160])
A.stop()
A.rec("rs2_done")
print("RS2 COMPLETE", flush=True)