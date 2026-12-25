"""mk_push11pre.py <b11 dir>: write <b11>/.push11pre.sh.tmp = push11.sh for ENV PREP outside the 11/12 window (user 12-24:
"outside: only 11/12 env prep, no GPU"; main 12-24 23:xZ: stage mb8 on 11/12 before 02:30Z). Only the window line changes:
instead of "02:30-14:30Z only" it refuses while any xlock_a0 coordinator for node-b0/12 runs on this workstation (a push must
never run under a hold that reads these files). Files only: no container, no GPU."""
import os
import sys

B = sys.argv[1]
s = open(os.path.join(B, "push11.sh")).read()
old = '''now=$(date -u +%s); open=$(date -u -d "$(date -u +%F) 02:30:00" +%s); close=$(date -u -d "$(date -u +%F) 14:30:00" +%s)
[ "$now" -ge "$open" ] && [ "$now" -lt "$close" ] || { echo "refusing: $(date -u +%T) is outside 02:30-14:30Z"; exit 6; }'''
new = '''# (push11pre, HARN 12-24) env prep at any time: refuse only while an 11/12 xlock_a0 hold runs from this workstation
pgrep -af "xlock_a0.sh" | grep -q "node-b[12]" && { echo "refusing: an xlock_a0 hold on node-b0/12 is running"; exit 6; }'''
assert s.count(old) == 1
s = s.replace(old, new)
s = s.replace("# push11.sh PATH...:", "# push11pre.sh PATH... (= push11.sh, env-prep window rule above). push11.sh PATH...:", 1)
open(os.path.join(B, ".push11pre.sh.tmp"), "w").write(s)
print("ok")
