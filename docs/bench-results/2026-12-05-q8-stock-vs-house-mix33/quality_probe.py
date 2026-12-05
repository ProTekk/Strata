#!/usr/bin/env python3
"""Quality probes: house Mix-33G (abliterated) vs stock Q8_0, same 0228 engine.
Per arm: 262K needle, 8 graded math problems, 4 graded code tasks (tests executed),
25K verbatim-reproduce fidelity. Thinking ON for math/code (house regime), temp 0."""
import json, re, subprocess, sys, tempfile
from pathlib import Path
D = Path(__file__).parent
sys.path.insert(0, str(D))
import hq_bench_ab as H

MATH = [
    ("A store has 120 apples. It sells 45 in the morning and 38 in the afternoon, then receives a delivery of 60 apples. How many apples does the store have now?", 97),
    ("A train travels 90 km in 1.5 hours. At the same speed, how far does it travel in 4 hours? (answer in km)", 240),
    ("Maya has 3 times as many stickers as Leo. Together they have 96 stickers. How many stickers does Leo have?", 24),
    ("A recipe needs 250 g of flour for every 8 cookies. How many grams of flour are needed for 28 cookies?", 875),
    ("A tank fills at 12 liters per minute and drains at 5 liters per minute. Starting empty, how many liters are in the tank after 25 minutes?", 175),
    ("Shirts cost 18 dollars each. You buy 3 shirts and pay with a 50-dollar gift card. How many more dollars do you owe?", 4),
    ("A number doubled plus 7 equals 31. What is the number?", 12),
    ("A class has 32 students. Three eighths of them wear glasses. How many students do NOT wear glasses?", 20),
]
CODE = [
    ("def merge_sorted(a, b): return a single sorted list containing all elements of the two sorted input lists a and b.",
     "assert merge_sorted([1,3,5],[2,4,6])==[1,2,3,4,5,6]\nassert merge_sorted([],[])==[]\nassert merge_sorted([1],[ ])==[1]\nassert merge_sorted([2,2],[1,2])==[1,2,2,2]"),
    ("def is_palindrome(s): return True if s reads the same forwards and backwards ignoring case and all non-alphanumeric characters, else False.",
     "assert is_palindrome('A man, a plan, a canal: Panama')==True\nassert is_palindrome('hello')==False\nassert is_palindrome('')==True\nassert is_palindrome('No lemon, no melon')==True"),
    ("def fibonacci(n): return the n-th Fibonacci number with fibonacci(0)=0 and fibonacci(1)=1.",
     "assert fibonacci(0)==0\nassert fibonacci(1)==1\nassert fibonacci(10)==55\nassert fibonacci(20)==6765"),
    ("def count_words(s): return a dict mapping each lowercase word in s to its count (words are whitespace-separated).",
     "assert count_words('the cat the')=={'the':2,'cat':1}\nassert count_words('')=={}\nassert count_words('One one TWO')=={'one':2,'two':1}"),
]

def req_think(content, gen):
    return {"messages": [{"role": "user", "content": content}], "max_tokens": gen,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": True}}

def grade_code(text, tests):
    blocks = re.findall(r"```python\s*(.*?)```", text, re.S)
    if not blocks:
        blocks = re.findall(r"```\s*(.*?)```", text, re.S)
    if not blocks:
        return False, "no code block"
    code = blocks[-1]
    with tempfile.TemporaryDirectory(dir="/home/jacob/.hermes/cache/scratch") as td:
        f = Path(td) / "t.py"
        f.write_text(code + "\n" + tests + "\nprint('ALL_TESTS_PASS')\n")
        try:
            r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, timeout=30, cwd=td)
            ok = "ALL_TESTS_PASS" in r.stdout
            return ok, (r.stderr.strip()[-200:] if not ok else "pass")
        except subprocess.TimeoutExpired:
            return False, "timeout"

out = []
for arm in ("house", "q8"):
    proc, bt, log = H.boot(arm, D / f"cfg-{arm}.json", D)
    print(f"boot {arm}: {bt:.1f}s", flush=True)
    # 262K needle
    nb = subprocess.run([str(H.PY), "/home/jacob/strata-0226-tq/terminal/tools/needle_bench.py",
                         "--lengths", "262k", "--depths", "50",
                         "--url", f"http://127.0.0.1:{H.PORT}", "--api-key", "test",
                         "--out", str(D / f"needle262-{arm}.json")],
                        capture_output=True, text=True, timeout=1800, cwd="/home/jacob/strata-0226-tq")
    tail = nb.stdout.strip()[-300:]
    print(f"NEEDLE262 {arm} rc={nb.returncode}: {tail}", flush=True)
    out.append({"arm": arm, "case": "needle262k", "rc": nb.returncode, "tail": tail})
    # math
    for i, (q, ans) in enumerate(MATH):
        rec, ttft, text, wall = H.stream(req_think(q + "\nThink it through, then end your reply with a line 'Answer: <number>' containing only the final number.", 16384))
        m = re.findall(r"Answer:\s*\$?([\d,]+(?:\.\d+)?)", text)
        got = m[-1].replace(",", "") if m else None
        ok = got is not None and float(got) == float(ans)
        row = {"arm": arm, "case": f"math{i}", "ok": ok, "expected": ans, "got": got,
               "completion_tokens": rec.get("predicted_n"), "wall_s": round(wall, 1)}
        out.append(row); print(json.dumps(row), flush=True)
        (D / f"math-{arm}-{i}.txt").write_text(text)
    # code
    for i, (spec, tests) in enumerate(CODE):
        rec, ttft, text, wall = H.stream(req_think("Write a Python function: " + spec + "\nReturn only one ```python code block containing the function, no other text.", 16384))
        ok, why = grade_code(text, tests)
        row = {"arm": arm, "case": f"code{i}", "ok": ok, "why": why,
               "completion_tokens": rec.get("predicted_n"), "wall_s": round(wall, 1)}
        out.append(row); print(json.dumps(row), flush=True)
        (D / f"code-{arm}-{i}.txt").write_text(text)
    # reproduce fidelity (thinking off, same shape as the battery case)
    content = H.reproduce_prompt("greenhouse", 25000)
    rec, ttft, text, wall = H.stream(H.req(content, 2200))
    ref_lines = [f"Line {i:03d}: {H.TOPICS['greenhouse'].strip()} Entry {i} verified." for i in range(1, 61)]
    hits = sum(1 for l in ref_lines if l in text)
    row = {"arm": arm, "case": "reproduce25k", "lines_verbatim": hits, "of": 60,
           "tg": rec.get("predicted_per_second"), "completion_tokens": rec.get("predicted_n")}
    out.append(row); print(json.dumps(row), flush=True)
    (D / f"reproduce-{arm}.txt").write_text(text)
    H.stop(proc)

with open(D / "quality.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print("\n=== SUMMARY ===", flush=True)
for arm in ("house", "q8"):
    rows = [r for r in out if r["arm"] == arm]
    math_ok = sum(1 for r in rows if r["case"].startswith("math") and r["ok"])
    code_ok = sum(1 for r in rows if r["case"].startswith("code") and r["ok"])
    rep = next(r for r in rows if r["case"] == "reproduce25k")
    nd = next(r for r in rows if r["case"] == "needle262k")
    print(f"{arm:6s} math {math_ok}/8  code {code_ok}/4  reproduce {rep['lines_verbatim']}/60  needle262 rc={nd['rc']} {nd['tail'].splitlines()[-1] if nd['tail'] else ''}", flush=True)
print("QUALITY_DONE", flush=True)
