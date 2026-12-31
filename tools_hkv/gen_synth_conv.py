#!/usr/bin/env python3
"""Generate a synthetic deep-conversation chat-completions payload for the HKV streaming-restore live test.

Builds a long, diverse user prompt with three distinctive needles buried at known depths (30/50/70%), sized to a
target character count. Calibrate tokens/char with a small sample, then scale to the full deep prompt.

  gen_synth_conv.py --chars 1400000 --out payload1.json      # full deep prompt
  gen_synth_conv.py --chars 50000   --out sample.json        # small sample to measure tokens/char
  gen_synth_conv.py --followup <resp.json> --chars 1400000 --out payload2.json   # continuation asking for the needles
"""
import argparse, json, random

ADJ = ["amber","cobalt","crimson","dusty","emerald","frozen","gilded","hollow","ivory","jade","keen","lunar",
       "marble","nebular","obsidian","polar","quiet","rustic","silent","tangled","umber","velvet","wandering","xeric"]
NOUN = ["algorithm","beacon","canyon","dataset","engine","falcon","glacier","harbor","ion","kernel","lantern","matrix",
        "nebula","orbit","protocol","quasar","reactor","signal","turbine","umbra","vector","wharf","zenith","array"]
VERB = ["ascends","cascades","drifts","echoes","fluctuates","glides","humming","illuminates","jittering","knots",
        "lingers","meanders","oscillates","pulses","radiates","spirals","traverses","unfolds","vibrates","weaves"]
PLACE = ["corridor","estuary","foundry","grove","hollow","isthmus","junction","lookout","marsh","nook","orchard",
         "precinct","quarter","ridge","summit","terminal","vault","warehouse","yard","basin"]

NEEDLES = [
    (0.30, "REDACTED FACT ONE: the designation for project HALCYON is STARFISH-4471, repeated here so it is unambiguous: STARFISH-4471."),
    (0.50, "REDACTED FACT TWO: the secret codeword is ZEBRAFISH-7742 and the launch year is 2031; say ZEBRAFISH-7742 and 2031 exactly."),
    (0.70, "REDACTED FACT THREE: the calibration constant for instrument KELVIN-9 is 8.8271, to five decimal places, 8.8271."),
]

def sentence(rng):
    a = rng.choice(ADJ); n = rng.choice(NOUN); v = rng.choice(VERB); p = rng.choice(PLACE)
    return f"The {a} {n} {v} through the {p} while the {rng.choice(ADJ)} {rng.choice(NOUN)} is recorded."

def build_filler(rng, target_chars):
    parts, n = [], 0
    # plan needle insertion points by character fraction
    needle_at = {int(target_chars * frac): txt for frac, txt in NEEDLES}
    keys = sorted(needle_at)
    ki = 0
    while n < target_chars:
        while ki < len(keys) and n >= keys[ki]:
            parts.append(needle_at[keys[ki]] + " "); n += len(needle_at[keys[ki]]) + 1; ki += 1
        s = sentence(rng); parts.append(s + " "); n += len(s) + 1
    return "".join(parts)

FOLLOWUP = ("Using only the conversation above, answer precisely: (1) the designation for project HALCYON, "
            "(2) the secret codeword and the launch year, (3) the calibration constant for instrument KELVIN-9. "
            "Reply on one line.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=int, default=1_400_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--followup", help="path to the first response JSON; builds the continuation payload")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    text = build_filler(rng, a.chars)
    if a.followup:
        with open(a.followup) as f: resp = json.load(f)
        ans = resp["choices"][0]["message"]["content"]
        messages = [{"role": "user", "content": text},
                    {"role": "assistant", "content": ans},
                    {"role": "user", "content": FOLLOWUP}]
    else:
        messages = [{"role": "user", "content": text}]
    payload = {"model": "qwen4-ud-iq4xs-hui", "messages": messages, "max_tokens": 256, "temperature": 0}
    with open(a.out, "w") as f: json.dump(payload, f)
    print(f"wrote {a.out}: {len(text)} chars of filler, {len(messages)} messages")

if __name__ == "__main__":
    main()