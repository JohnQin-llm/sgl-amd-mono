"""mk_b11_11.py <b11 dir>: write the pairB copies of the 05/08 queue build scripts (temp names, the caller mv's them):
  .q11cbm.sh.tmp        = q58cbm.sh: hosts node-b0 / node-b1, build window 02:30-14:05Z
  .s2_cbmgate11.sh.tmp  = s2_cbmgate.sh: 11 / 12 in place of 05 / 08 (s2_cbm_11.out / s2_cbm_12.out, "11==12", ONECACHE_NEEDED 11 [..])
  .s2_onecache11.sh.tmp = s2_onecache.sh: copy 11 -> 12 (12's own build kept in h3/cache_n12_1225)
Every other line is unchanged."""
import os
import sys

B = sys.argv[1]


def port(src, dst, reps):
    s = open(os.path.join(B, src)).read()
    for a, b in reps:
        n = s.count(a)
        assert n >= 1, (src, a)
        s = s.replace(a, b)
    open(os.path.join(B, dst), "w").write(s)


port("q58cbm.sh", ".q11cbm.sh.tmp", [
    ("# q58cbm.sh <host node-a0|node-a1>", "# q11cbm.sh <host node-b0|node-b1> (HARN 12-24: q58cbm.sh for the pairB pair; build window 02:30-14:05Z)"),
    ("case $h in node-a0|node-a1) ;; *) echo \"refusing: q58cbm is for node-a0/08 only\"; exit 5;; esac",
     "case $h in node-b0|node-b1) ;; *) echo \"refusing: q11cbm is for node-b0/12 only\"; exit 5;; esac"),
    ("[ $m -ge 870 ] || [ $m -lt 125 ] || { echo \"refusing: outside the 05/08 build window (14:30-02:05Z)\"; exit 6; }",
     "[ $m -ge 150 ] && [ $m -lt 845 ] || { echo \"refusing: outside the 11/12 build window (02:30-14:05Z)\"; exit 6; }"),
])

port("s2_cbmgate.sh", ".s2_cbmgate11.sh.tmp", [
    ("# s2_cbmgate.sh <batch>... (TP8S2 12-24): read-only gate of s2_cbm.sh batches on node-a0 AND node-a1",
     "# s2_cbmgate11.sh (HARN 12-24: s2_cbmgate.sh for node-b0 / node-b1) <batch>...: read-only gate of builds on node-b0 AND node-b1"),
    ("H05=${NODE_A0_SSH}; H08=${NODE_A1_SSH}",
     "H05=${NODE_B0_SSH}; H08=${NODE_B1_SSH}"),
    ("say \"builds ended: running 05=$a 08=$b\"", "say \"builds ended: running 11=$a 12=$b\""),
    ("for h in 05 08; do HH=$H05; [ $h = 08 ] && HH=$H08", "for h in 11 12; do HH=$H05; [ $h = 12 ] && HH=$H08"),
    ("  for h in 05 08; do f=s2_cbm_$h.out", "  for h in 11 12; do f=s2_cbm_$h.out"),
    ("s2_cbm_05.out | sed", "s2_cbm_11.out | sed"),
    ("s2_cbm_08.out | sed", "s2_cbm_12.out | sed"),
    ("note=\" 05==08 [$d5]\"; else note=\" ONECACHE_NEEDED 05 [$d5] 08 [$d8]\"",
     "note=\" 11==12 [$d5]\"; else note=\" ONECACHE_NEEDED 11 [$d5] 12 [$d8]\""),
    ("vspill [1-9]\" s2_cbm_05.out", "vspill [1-9]\" s2_cbm_11.out"),
    ("s2_cbm_05.out | cut -c1-220 | sed 's/^/  [05] /'", "s2_cbm_11.out | cut -c1-220 | sed 's/^/  [11] /'"),
])

port("s2_onecache.sh", ".s2_onecache11.sh.tmp", [
    ("# s2_onecache.sh <cache>... (TP8S2 12-24): the one-cache rule for node-a0/08 holds: copy h3/cache/<cache> 05 -> 08",
     "# s2_onecache11.sh (HARN 12-24: s2_onecache.sh for node-b0/12) <cache>...: the one-cache rule: copy h3/cache/<cache> 11 -> 12"),
    ("H05=${NODE_A0_SSH}; H08=${NODE_A1_SSH}",
     "H05=${NODE_B0_SSH}; H08=${NODE_B1_SSH}"),
    ("cache_n08_1224", "cache_n12_1225"),
    ("missing / empty on 05\"", "missing / empty on 11\""),
    ("(05 -> 08 at $t)", "(11 -> 12 at $t)"),
    ("ONECACHE FAIL $c 05 [$d5] 08 [$d8]", "ONECACHE FAIL $c 11 [$d5] 12 [$d8]"),
])
print("ok")
