"""mk_nodeb0_drafts.py <queue dir>: the pairB (node-b0/12) drafts of the 05/08 mb8 queue items -> <queue>/drafts_pairB/*.json
(inert there: TP8S5 moves the ones to run into queue/ and sets their order). Variants: <id>.json = mb8 only (its caches come
from 05/08 via cache11.sh / pairB_open.sh with a digest proof); <id>.build.json = the same plus the 05/08 build items built
on 11/12 (use it when the cache is NOT in HARN/caches11; FRESH rule: never both)."""
import copy
import json
import os
import sys

Q = sys.argv[1]
OUT = os.path.join(Q, "drafts_pairB")
os.makedirs(OUT, exist_ok=True)
V11 = {"src": "${WS}/tp4mono/campaign/lanes/HARN/mb8_v11d", "dst": "forge/HARN/mb8_v11d"}
MB8 = "/k/HARN/mb8_v11d/mb8.sh"
RT = ["main", "a8c5e66b4759c3c30"]


def load(name):
    for d in ("", "pending", "active", "done"):
        p = os.path.join(Q, d, name)
        if os.path.exists(p):
            return json.load(open(p))
    raise SystemExit(f"missing {name}")


def put(d, name):
    p = os.path.join(OUT, name)
    with open(p + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(p + ".tmp", p)
    print("wrote", p)


# 1. A-A calibration: the first pairB mb8 job (node noise of 11/12; base + base~2 = v11d's twin)
put({
    "id": "g11_mb8aa_0230", "owner": "HARN (mb8) for TP8S5 / main", "pair": "pairB", "kind": "hold", "order": 1.0,
    "what": ("mb8 A-A on node-b0/12 (first 11/12 mb8 job; prices node noise): MONO-B c8 m0 + its twin m0~2 (same objects, "
             "another placement), mix/mxa/sl/fu at ctx 120720, 3 rounds; cache monob_c8_m0 from 05/08 (cache11 digest "
             "bdf5d45cc13d859f). [E] A-A and |twin| <= 0.3 us/layer, level ~73.7 mix raw as on 05/08; step ~3 min"),
    "new_code": False, "stage": [V11],
    "plan": [f"H_mb8aa 900 gen env MB8_ROUNDS=3 bash {MB8} aa11 B=/k/MONO-B/c8:/k/MONO-B/cyc8:02e696eaa013:m0"],
    "report_to": RT,
}, "g11_mb8aa_0230.json")

# 2. MOE kit 3b
src = load("MB8_moe3b_2300.json")
b = load("B_moe3b_2255.json")
d = {k: v for k, v in src.items() if k in ("owner", "what", "new_code", "noop_evidence", "report_to")}
d.update({"id": "g11_mb8moe3b", "pair": "pairB", "kind": "hold", "order": 3.0, "stage": [V11],
          "plan": [f"H_mb8moe3b 1200 gen bash {MB8} moe3b M=lr8:/k/MOE/lr8_m3b/moe_m3b_keys.sh:mono:b3,fy,mk,fd,fc"]})
d["what"] = "(node-b0/12 copy of MB8_moe3b_2300) " + d["what"]
put(d, "g11_mb8moe3b.json")
db = copy.deepcopy(d)
db["id"] = "g11_mb8moe3b_b"
db["stage"] = b["stage"] + [V11]
db["build"] = copy.deepcopy(b["build"])
db["what"] = "(build on 11/12 + mb8) " + d["what"]
put(db, "g11_mb8moe3b.build.json")

# 3. ATTN k3 decomposed
src = load("MB8_attnK3D_2255.json")
b = load("B_attnK3D_2255.json")
d = {k: v for k, v in src.items() if k in ("owner", "what", "new_code", "noop_evidence", "report_to")}
d.update({"id": "g11_mb8k3d", "pair": "pairB", "kind": "hold", "order": 3.1, "stage": [V11],
          "plan": [f"H_mb8k3d 1500 gen bash {MB8} scrk3d SAT3D=lr8:/k/ATTN/lr8_k3d/attn_k3d_keys.sh:mono:b3,k3u,k3g,k13 "
                   "SAT3DF=lr8:/k/ATTN/lr8_k3d/attn_k3d_keys.sh:mono:b3f,k3uf SAT=lr8:/k/ATTN/lr8_k1/attn_k1_keys.sh:mono:b,k1"]})
d["what"] = "(node-b0/12 copy of MB8_attnK3D_2255, mb8 v11d: twin on) " + d["what"]
put(d, "g11_mb8k3d.json")
db = copy.deepcopy(d)
db["id"] = "g11_mb8k3d_b"
db["stage"] = b["stage"] + [V11]
db["build"] = copy.deepcopy(b["build"])
db["what"] = "(build on 11/12 + mb8) " + d["what"]
put(db, "g11_mb8k3d.build.json")

# 4. MONO-A md3 CONFIRM part 3 leftovers (if MB8_c8md3_2300 did not finish on 05/08)
src = load("MB8_c8md3_2300.json")
d = {k: v for k, v in src.items() if k in ("owner", "what", "new_code", "noop_evidence", "report_to")}
d.update({"id": "g11_mb8c8md3", "pair": "pairB", "kind": "hold", "order": 2.0, "stage": [V11],
          "plan": ["A_c8ipf 300 gen bash /k/MONO-A/ipfg/ipfgate_g.sh /w/t8/cache/monoa_c8md3_md3",
                   f"A_mb8c8 1500 gen env MB8_GRAPHS=mix,sl,fu bash {MB8} md3c8 P=/k/MONO-A/c8md3:/k/MONO-B/cyc8:c45694b22eb5:b,md3"]})
d["what"] = "(node-b0/12 copy of MB8_c8md3_2300 if it did not finish on 05/08; v11d twin on) " + d["what"]
put(d, "g11_mb8c8md3.json")
