#!/usr/bin/env python3

import collections
import json
import random
import sys

def dump(o, n):
    print(f"{len(o)} entries written to {n}")
    with open(n, "w") as f:
        f.write(json.dumps(o))

with open(sys.argv[1], "r") as f:
    orig = json.loads(f.read())
with open(sys.argv[2], "r") as f:
    gen = json.loads(f.read())

human_phishing = []
llm_phishing = []
human_valid = []
llm_valid = []

for x in orig:
    n = x["No."]
    s = x["Source"]
    t = x["Type"]
    y = x["Year"]
    cb = x["Created by"]
    m = x["Motivation"]
    u = x["URL"]
    b = x["Body"]
    if x["Language"] != "en":
        continue
    if t not in ["Phishing", "Valid"]:
        assert t == "Spam"
        continue
    if s != "Manual":
        continue

    r = [g for g in gen if g["Original_ID"] == n]
    assert len(r) == 6
    y = random.choice(r)
    if t == "Phishing":
        human_phishing.append(x)
        llm_phishing.append(y)
    else:
        human_valid.append(x)
        llm_valid.append(y)
    
dump(human_phishing, "human_phishing.json")
dump(llm_phishing, "llm_phishing.json")
dump(human_valid, "human_valid.json")
dump(llm_valid, "llm_valid.json")
