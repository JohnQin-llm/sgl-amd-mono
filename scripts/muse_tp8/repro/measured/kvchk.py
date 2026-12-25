"""kvchk.py <server log> <pin full> <pin swa> <eq|le> <ranks>: KV pool pin check on the FINAL pool line of every rank.
SGLang 2081 prints two "Use sliding window memory pool. full_layer_tokens=F, swa_layer_tokens=S" lines a rank: the
memory-derived pre-cap sizing first, then the capped pool (--max-total-tokens); the ce02 / 12-21 SGLang printed one. The
last line a rank is the one allocated; "Full KV Cache is allocated ... #tokens: N" (when present) must equal its F.
eq: every rank's final (F, S) == the pin (TEP8). le: all ranks equal and F <= pin (TP4 control).
Prints KVCHK lines; the last one is "KVCHK PASS ..." (exit 0) or "KVCHK FAIL ..." (exit 1)."""
import re
import sys

f, mtt, swaw, mode, nr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
final, pre, alloc = {}, {}, {}
for line in open(f, errors="replace"):
    m = re.search(r"\bTP(\d+)\b.*Use sliding window memory pool\. full_layer_tokens=(\d+), swa_layer_tokens=(\d+)", line)
    if m:
        r = int(m[1])
        if r in final:
            pre.setdefault(r, []).append(final[r])
        final[r] = (int(m[2]), int(m[3]))
        continue
    m = re.search(r"\bTP(\d+)\b.*Full KV Cache is allocated\..*#tokens: (\d+)", line)
    if m:
        alloc[int(m[1])] = int(m[2])
ranks = sorted(final)
fin = {r: f"{final[r][0]}/{final[r][1]}" for r in ranks}
print(f"KVCHK final pool (last line a rank, full/swa): {fin}")
if pre:
    print("KVCHK pre-cap sizing lines (logged only): " + str({r: [f"{a}/{b}" for a, b in v] for r, v in sorted(pre.items())}))
print("KVCHK Full KV Cache allocated #tokens: " + (str({r: alloc[r] for r in sorted(alloc)}) if alloc else "none"))
bad = []
if len(ranks) != nr:
    bad.append(f"{len(ranks)} ranks with a pool line, want {nr}")
for r in ranks:
    F, S = final[r]
    if mode == "eq" and (F, S) != (mtt, swaw):
        bad.append(f"TP{r} {F}/{S} != pin {mtt}/{swaw}")
    if mode == "le" and F > mtt:
        bad.append(f"TP{r} full {F} > pin {mtt}")
    if r in alloc and alloc[r] != F:
        bad.append(f"TP{r} allocated #tokens {alloc[r]} != final pool {F}")
if mode == "le" and len({final[r] for r in ranks}) > 1:
    bad.append("ranks differ")
print(f"KVCHK {'PASS' if not bad else 'FAIL'} ({mode}, pin {mtt}/{swaw}, {len(ranks)}/{nr} ranks)" + ("" if not bad else ": " + "; ".join(bad)))
sys.exit(1 if bad else 0)
