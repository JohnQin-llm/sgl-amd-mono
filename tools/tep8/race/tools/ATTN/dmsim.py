#!/usr/bin/env python3
"""ATTN: CPU check of the DM job / merge maps (attention.py lv bit 50): bijection over jobs, task roles, merge roles,
die-locality of every merge's producers (ROT=0: role R on die (R & 7) >> 2)."""
BLOCKS, H, RT = 256, 2, 4
def tasks(R, counts, TT, ntt, nps):
    starts = [0]
    for c in counts[:-1]: starts.append(starts[-1] + c)
    total = starts[-1] + counts[-1]
    def decode(job, FL):
        r = max(rr for rr in range(R) if job >= starts[rr]); base = starts[r]
        np_r = (counts[r]) // (H * TT) if FL else nps[r]
        local = job - base; tn = TT * np_r; qj = local // tn; j = local - qj * tn; h = qj % H
        full = (np_r // 8) * 8; g, w = j // (8 * TT), j % (8 * TT); jt = j - TT * full; tail = max(np_r - full, 1)
        if j < TT * full: p, rt0 = g * 8 + w % 8, (w // 8) * ntt
        else: p, rt0 = full + jt % tail, (jt // tail) * ntt
        return r, h, rt0, p
    return starts, total, decode
def check(name, R, nps, TT, ntt, FL, MQ=2):
    counts = [n * H * TT for n in nps]
    starts, total, decode = tasks(R, counts, TT, ntt, nps)
    seen = {}; role_of = {}
    for bid in range(BLOCKS):
        x = bid & 7; d = x >> 2; k = (bid >> 3) * 4 + (x & 3)
        for i in range(k, total // 2, BLOCKS // 2):
            r = max(rr for rr in range(R) if i >= starts[rr] // 2)
            job = starts[r] + d * (counts[r] // 2) + (i - starts[r] // 2)
            assert job not in seen, (name, job); seen[job] = bid
            rr, h, rt0, p = decode(job, FL); assert (h * 2) // H == d, (name, job, h, d)
            role_of[(rr, h, rt0, p)] = bid
    assert sorted(seen) == list(range(total)), name
    n_l2 = R * H * RT * MQ; PER_R = (H // 2) * RT * MQ; mseen = {}; mdie_ok = 0; mtot = 0
    for bid in range(BLOCKS):
        x = bid & 7; d = x >> 2; kd = ((BLOCKS - 1 - bid) >> 3) * 4 + (x & 3)
        for m in range(kd, n_l2 // 2, BLOCKS // 2):
            r_m = m // PER_R; j2 = (r_m * H + d * (H // 2)) * (RT * MQ) + (m - r_m * PER_R)
            assert j2 not in mseen; mseen[j2] = bid
            j1 = j2 // MQ; rt = j1 % RT; h = (j1 // RT) % H; r = j1 // (RT * H)
            prods = [b for (rr, hh, rt0, p), b in role_of.items() if rr == r and hh == h and rt0 <= rt < rt0 + ntt]
            mtot += 1; mdie_ok += all(((b & 7) >> 2) == d for b in prods)
    assert sorted(mseen) == list(range(n_l2)), name
    troles = sorted(seen.values()); mroles = sorted(mseen.values())
    print(f"{name}: jobs {total} task roles {troles[0]}..{troles[-1]} (n {len(set(troles))}) merge roles {mroles[0]}..{mroles[-1]} die-local merges {mdie_ok}/{mtot}")
check("SL R1 np5", 1, [5], 4, 1, False)
check("SL R1 np6", 1, [6], 4, 1, False)
check("SL R2 np6,5", 2, [6, 5], 4, 1, False)
check("FL R1 59 padded 64", 1, [64], 2, 2, True)
check("FL R1 59", 1, [59], 2, 2, True)
