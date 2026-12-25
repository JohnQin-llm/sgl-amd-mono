#!/bin/bash
# cache11.sh pull|install|check <cache>...   (HARN 12-24 23:xZ, mb8 on node-b0/12): move FlyDSL caches built on node-a0/08 to
# node-b0/12 WITHOUT rebuilding, and prove they are the same objects (the cache digest = sha256 over every .pkl entry by
# name + content, b11/h3/work/cache_digest.sh's form, the digest kc.sh / s2_cbmgate print as "DIG").
#   pull     node-a0 h3/cache/<c> -> workstation store HARN/caches11/<c> (temp + mv); prints PULL <c> <n> <digest>.
#            Read-only on 05; never while a timed hold runs (refused if an xlock_a0 / b11 driver runs on this workstation).
#   install  store -> node-b0 AND node-b1 h3/cache/<c> (temp dir + mv, our files, a+rX); an existing h3/cache/<c> is never
#            overwritten: equal digest = "CACHE11 SAME", different = "CACHE11 FAIL exists-differs". After the copy the node's
#            digest must equal the store's (= 05's) -> "CACHE11 OK <c> <node> <n> <digest>", else "CACHE11 FAIL".
#   check    print each node's digest of h3/cache/<c> next to the store's (read-only).
# No container, no GPU. Exit 0 only if every cache passed.
set -u
D=$(cd "$(dirname "$0")" && pwd); S=$D/../../../HARN/caches11
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H05=${NODE_A0_SSH}
DG='cd "$1" 2>/dev/null || { echo "0 none"; exit 0; }; n=$(find . -name "*.pkl" -type f | wc -l); d=$(find . -name "*.pkl" -type f | sort | xargs -r sha256sum | sha256sum | cut -c1-16); echo "$n $d"'
ldig() { bash -c "$DG" _ "$1"; }
cmd=${1:?pull|install|check}; shift
mkdir -p "$S"; rc=0
for c in "$@"; do
  case $c in */*|.*|'') echo "CACHE11 FAIL $c: bad name"; rc=1; continue;; esac
  case $cmd in
    pull)
      pgrep -af "xlock_a0.sh|\.s2h[A-Za-z0-9]+run\.sh|\.th[0-9]run" | grep -v pgrep | grep -q . && { echo "CACHE11 FAIL $c: a hold / train driver runs (no pull during a timed job)"; rc=1; continue; }
      [ -d "$S/$c" ] && { echo "PULL $c already in the store $(ldig "$S/$c")"; continue; }
      t=$S/.pull_${c}_$$; mkdir -p "$t"
      timeout 120 ssh $SSHO $H05 "tar -C ~/tp4mono/tp8s/b11/h3/cache -cf - $c" | tar -C "$t" -xf - || { echo "CACHE11 FAIL $c: pull"; rc=1; continue; }
      d05=$(timeout 60 ssh $SSHO $H05 "bash ~/tp4mono/tp8s/b11/h3/work/cache_digest.sh ~/tp4mono/tp8s/b11/h3/cache/$c")
      dl=$(ldig "$t/$c")
      [ "$dl" = "$d05" ] && [ "${dl%% *}" != 0 ] || { echo "CACHE11 FAIL $c: pulled [$dl] != 05 [$d05]"; rc=1; continue; }
      mv "$t/$c" "$S/$c" && rmdir "$t" && echo "PULL $c $dl (== node-a0)" ;;
    install)
      [ -d "$S/$c" ] || { echo "CACHE11 FAIL $c: not in the store (pull it, or build it on 11/12)"; rc=1; continue; }
      ds=$(ldig "$S/$c")
      for h in node-b0 node-b1; do H=${SSH_USER}@node-$h
        dn=$(timeout 60 ssh $SSHO $H "bash ~/tp4mono/tp8s/b11/h3/work/cache_digest.sh ~/tp4mono/tp8s/b11/h3/cache/$c" 2>/dev/null)
        if [ "${dn%% *}" != 0 ] && [ -n "$dn" ]; then
          if [ "$dn" = "$ds" ]; then echo "CACHE11 SAME $c $h $dn"; else echo "CACHE11 FAIL $c $h exists-differs node [$dn] store [$ds]"; rc=1; fi
          continue
        fi
        tar -C "$S" -cf - "$c" | timeout 120 ssh $SSHO $H "cd ~/tp4mono/tp8s/b11/h3/cache && mkdir -p .inst_$$ && tar -C .inst_$$ -xf - && chmod -R a+rX .inst_$$ && mv .inst_$$/$c $c && rmdir .inst_$$" ||
          { echo "CACHE11 FAIL $c $h: copy"; rc=1; continue; }
        dn=$(timeout 60 ssh $SSHO $H "bash ~/tp4mono/tp8s/b11/h3/work/cache_digest.sh ~/tp4mono/tp8s/b11/h3/cache/$c")
        if [ "$dn" = "$ds" ]; then echo "CACHE11 OK $c $h $dn (== store == node-a0)"; else echo "CACHE11 FAIL $c $h node [$dn] store [$ds]"; rc=1; fi
      done ;;
    check)
      echo "CHECK $c store [$( [ -d "$S/$c" ] && ldig "$S/$c" || echo none)] 11 [$(timeout 60 ssh $SSHO ${NODE_B0_SSH} "bash ~/tp4mono/tp8s/b11/h3/work/cache_digest.sh ~/tp4mono/tp8s/b11/h3/cache/$c")] 12 [$(timeout 60 ssh $SSHO ${NODE_B1_SSH} "bash ~/tp4mono/tp8s/b11/h3/work/cache_digest.sh ~/tp4mono/tp8s/b11/h3/cache/$c")]" ;;
    *) echo "usage: cache11.sh pull|install|check <cache>..."; exit 5 ;;
  esac
done
exit $rc
