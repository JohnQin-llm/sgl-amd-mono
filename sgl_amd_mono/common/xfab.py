# SPDX-License-Identifier: Apache-2.0
"""All-reduce and all-gather for SGLang's TP group over this package's peer memory (``peer.py``):
on a gfx1250 UALink / UALoE vPod the TP group's collectives run on the fabric the monokernels
already use, across nodes, instead of RCCL. SGLang builds it (``build_communicator``) when
SGLANG_AMD_MONO_XFAB=1 and routes its out-of-place all-reduce and its all-gather into a tensor
here when ``should_all_reduce`` / ``should_all_gather`` admit the call.

- all-reduce (bf16, sum): one-shot up to ``oneshot_max`` bytes (every rank pushes its input to
  every peer, each sums), two-shot above (reduce-scatter + all-gather of 1 / W shards). Every rank
  sums the W inputs in fp32 in rank order and rounds once to bf16: the same bits on every rank and
  on either path, independent of timing; not RCCL's bits (RCCL rounds to bf16 at each step, in
  its own order). A bf16 pair word of all ones (a NaN pair) travels as 0xFFC0FFC0.
- reduce-scatter (bf16; SGLang's reduce_scatter_tensor, prefill's sequence-parallel layers): the
  two-shot's first half, the same numerics.
- all-to-all (any dtype, equal blocks; prefill's Ulysses attention): a copy, bitwise, the flagged form.
- all-gather (any dtype, a multiple of 8 B a rank): a copy, bitwise. One hop (tagged pairs) up to
  ``AG_LIMIT`` a rank, a flagged gather at 1x the bytes above (prefill).

Rank skew: a kernel's waits are bounded (5 s), but SGLang's host work between two collectives is not (a JIT
compile on the first pass at a new shape, graph-capture warmups). So (1) a communicator built with
``armed=False`` admits nothing until ``arm()`` (SGLang arms it when graph capture starts, after loading), and
(2) the first eager call of each (op, size) waits on a host barrier of the CPU group before its launch, so the
ranks enter it together; replays and later calls do not. Every rank sees the same calls, so they decide alike.

Construction is collective on the TP group's CPU (gloo) group and refuses on every rank together
(the reasons logged). After the peer handshake every kernel is compiled on every rank, then a
barrier, then a self-test of each path against a host reference, agreed across ranks; only then
does a launch wait on a peer. Every wait has a deadline (at most 5 s, from the first check); a
timeout flags every peer and stops the launch (the guard). One collective is in flight a process
at a time (stream order), as with RCCL.
"""

from __future__ import annotations

import logging
import os
import socket

import torch
import torch.distributed as dist

from sgl_amd_mono.common.xfab_layout import (
    AG_LIMIT,
    AR_LIMIT,
    CTL_WORDS,
    FLAG_BYTES,
    GUARD_WORDS,
    ONESHOT_LIMIT,
    W_MAX,
    blocked_grid,
    gather_grid,
    layout,
    oneshot_grid,
    twoshot_grid,
)

logger = logging.getLogger(__name__)

ENV = "SGLANG_AMD_MONO_XFAB"
DEADLINE_ENV = "SGLANG_AMD_MONO_XFAB_DEADLINE_S"  # default and cap 5
ONESHOT_ENV = "SGLANG_AMD_MONO_XFAB_ONESHOT_KB"  # tuning, until the pod sweep fixes it
STOP_ENV = "SGLANG_AMD_MONO_XFAB_STOP"  # test hook: 0 keeps a failed launch running (tests read the words)
# test hook: the most CTAs a looping launch (two-shot, reduce-scatter, big gather, all-to-all) takes; the 1-GPU
# loopback runs W processes on one GPU, whose launches must all be resident at once
GRID_CAP_ENV = "SGLANG_AMD_MONO_XFAB_GRID_CAP"
# test hook (an A/B for the pod sweep): "pinned" allocates the fabric buffer as ATOM's hip_fabric does
# (hipMemAllocationTypePinned, L2-cached on its own GPU) instead of peer.py's uncached type
FABRIC_TYPE_ENV = "SGLANG_AMD_MONO_XFAB_FABRIC_TYPE"
# the largest call (bytes of the bigger of input / output) xfab takes; larger ones keep SGLang's default path.
# Default: no limit. A decode-only arm sets it to 1024 (KB), so prefill's RS / AG / all-to-all stay on RCCL.
MAX_KB_ENV = "SGLANG_AMD_MONO_XFAB_MAX_KB"
# the ops xfab admits (comma list of ar, ag, rs, a2a; default all). "ag" alone keeps every reduction (AR / RS)
# and the all-to-all on the default path, so their numerics do not move; the all-gather is a copy (bitwise).
OPS_ENV = "SGLANG_AMD_MONO_XFAB_OPS"
OPS_ALL = ("ar", "ag", "rs", "a2a")
_ALLOC_PINNED = 0x1  # hipMemAllocationTypePinned (ATOM hip_fabric.ALLOC_TYPE_PINNED)
DEADLINE_CAP_S = 60.0  # SGLang's plugin deadline cap (kernel_plugins/amd/binding.py MAX_DEADLINE_S)
DEADLINE_DEFAULT_S = 5.0
SENT_NAN = -4128832  # sync.SENT_NAN: what a pushed all-ones word becomes


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _local_refusal(device: torch.device, world: int) -> str | None:
    if not 2 <= world <= W_MAX:
        return f"TP group of {world} ranks (2 .. {W_MAX})"
    if not (torch.cuda.is_available() and torch.version.hip):
        return "not a ROCm device"
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if not arch.startswith("gfx125"):
        return f"{arch} (gfx1250 only)"
    try:
        from sgl_amd_mono.common import guard
        from sgl_amd_mono.common import xfab_kernels  # noqa: F401
    except Exception as err:  # noqa: BLE001 - FlyDSL missing or broken: refuse, do not crash serving
        return f"kernel import: {err!r}"
    if guard.GUARD_WORDS != GUARD_WORDS or guard.FLAG_BYTES != FLAG_BYTES:
        return "guard block layout changed"
    return None


def _agree(group, value) -> list:
    out: list = [None] * dist.get_world_size(group)
    dist.all_gather_object(out, value, group=group)
    return out


def _all_ok(group, ok: bool) -> bool:
    t = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item())


def build_communicator(group, device, rank: int, world: int, armed: bool = True) -> "FabricCommunicator | None":
    """The TP group's fabric communicator, or None on every rank (each reason logged). Collective
    on ``group`` (the CPU group); every rank calls it with SGLANG_AMD_MONO_XFAB set alike.
    ``armed=False``: it admits no call until ``arm()``."""
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    why = _local_refusal(device, world)
    from sgl_amd_mono.common import peer

    try:
        kind = peer.peer_mem_kind()
    except ValueError as err:
        kind, why = "invalid", why or str(err)
    fabric_ok = why is None and peer.fabric_supported(device.index)
    infos = _agree(group, (rank, socket.gethostname(), kind, why, fabric_ok))
    nodes = len({i[1] for i in infos})
    reasons = [f"rank {i[0]}: {i[3]}" for i in infos if i[3]]
    # the transport follows the deployment (ATOM runner: transport="fabric" if is_multinode_tp): a group over
    # several hosts takes fabric handles, and is refused where a rank cannot export them (ATOM deployment.py
    # peer_memory_refusals); one host keeps SGLANG_AMD_MONO_PEER_MEM
    if nodes > 1:
        kind = "fabric"
        reasons += [f"rank {i[0]}: no FABRIC handles (the group spans nodes)" for i in infos if not i[4] and not i[3]]
    if reasons:
        logger.warning("[AR] xfab off: %s", "; ".join(reasons))
        return None
    try:
        saved = os.environ.get(peer.PEER_MEM_ENV)
        os.environ[peer.PEER_MEM_ENV] = kind  # read by PeerBuffer, the same on every rank
        try:
            comm = FabricCommunicator(group, device, rank, world, nodes, armed=armed)
        finally:
            if saved is None:
                os.environ.pop(peer.PEER_MEM_ENV, None)
            else:
                os.environ[peer.PEER_MEM_ENV] = saved
    except Exception as err:  # noqa: BLE001 - every rank reaches the agreement below
        logger.warning("[AR] xfab off: rank %d: %r", rank, err)
        comm = None
    # the constructor's own exchanges agree on the handshake; this agrees on the whole build
    if not _all_ok(group, comm is not None and comm.ok):
        if comm is not None:
            logger.warning("[AR] xfab off: another rank failed its build or self-test")
        return None
    if rank == 0:
        logger.info(
            "[AR] xfab on: own fabric all-reduce / all-gather (%d ranks, %d nodes, peer memory %s, "
            "one-shot <= %d KB, two-shot <= %d MB, all-gather <= %d KB a rank, deadline %.1f s, %s; "
            "ops %s, max %d KB a call)",
            world, nodes, kind, comm.oneshot_max >> 10, AR_LIMIT >> 20, AG_LIMIT >> 10, comm.deadline_s,
            "armed" if armed else "armed at graph capture", ",".join(o for o in OPS_ALL if o in comm.ops),
            comm.max_bytes >> 10,
        )  # fmt: skip
    return comm


class FabricCommunicator:
    """One fabric ``PeerBuffer`` (``xfab_layout.layout``) and the control buffer; the three launches."""

    def __init__(self, group, device: torch.device, rank: int, world: int, nodes: int = 1, armed: bool = True):
        from sgl_amd_mono.common import guard
        from sgl_amd_mono.common import xfab_kernels as xk
        from sgl_amd_mono.common.peer import PeerBuffer

        self.ok = False
        self.group, self.device, self.rank, self.W, self.nodes = group, device, rank, world, nodes
        self.lay = layout(world)
        kb = int(os.environ.get(ONESHOT_ENV, str(ONESHOT_LIMIT >> 10)))
        self.oneshot_max = max(0, min(kb << 10, ONESHOT_LIMIT))
        self.deadline_s = min(float(os.environ.get(DEADLINE_ENV, str(DEADLINE_DEFAULT_S))), DEADLINE_CAP_S)
        self.armed = True  # the self-test runs armed; ``armed`` applies after it
        self._seen: set = set()  # (op, bytes) whose first eager call had its host barrier
        self._compiled: dict = {}  # id(launch) -> (launch, its CompiledFunction); filled by the self-test's calls
        self.stop = os.environ.get(STOP_ENV, "1") != "0"
        self.grid_cap = max(1, int(os.environ.get(GRID_CAP_ENV, "1000000")))
        self.max_bytes = int(os.environ.get(MAX_KB_ENV, str(AR_LIMIT >> 10))) << 10
        ops = {o.strip() for o in os.environ.get(OPS_ENV, ",".join(OPS_ALL)).split(",") if o.strip()}
        bad = ops - set(OPS_ALL)
        if bad:
            raise ValueError(f"{OPS_ENV}: unknown ops {sorted(bad)} (known: {OPS_ALL})")
        self.ops = frozenset(ops)
        # collective; raises PeerMemoryError on every rank together
        from sgl_amd_mono.common import peer as _peer

        self.fabric_type = os.environ.get(FABRIC_TYPE_ENV, "uncached")
        saved = _peer._ALLOC_UNCACHED
        if self.fabric_type == "pinned":
            _peer._ALLOC_UNCACHED = _ALLOC_PINNED  # read by _FabricBuffer._prop during this construction only
        try:
            self.pb = PeerBuffer(self.lay["bytes"], group, rank, world, device)
        finally:
            _peer._ALLOC_UNCACHED = saved
        lay = self.lay
        with torch.cuda.device(device):
            self.pb.bytes.zero_()
            for r in ("os", "ts"):  # sentinel regions: SENT words until a peer pushes
                self.pb.bytes[lay[r] : lay[r] + lay[f"{r}_bytes"]].fill_(0xFF)
            self.ctl = torch.zeros(CTL_WORDS, dtype=torch.int32, device=device)
            ticks = guard.deadline_ticks(self.deadline_s)
            lo = ticks & 0xFFFFFFFF
            self.ctl[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
            self.ctl[guard.GUARD_DEADLINE + 1] = ticks >> 32
            torch.cuda.synchronize(device)
            # every kernel compiled on every rank before any launch waits on a peer; the agreement is
            # also the barrier that puts every rank's armed regions before any rank's first push
            try:
                self._os, self._ts, self._rs, self._ag, self._bg, self._a2a = xk.compile_all(world, self.stop)
                compiled = None
            except Exception as err:  # noqa: BLE001 - every rank must still reach the agreement
                compiled = err
        if not _all_ok(group, compiled is None):
            raise RuntimeError(f"kernel compile failed on {'this' if compiled else 'another'} rank: {compiled!r}")
        self.ok = self.self_test()
        self.armed = armed

    def arm(self) -> None:
        """Admit calls from now on (every rank at the same point, e.g. graph capture's start)."""
        self.armed = True

    def _enter(self, op: str, nbytes: int) -> None:
        """The first eager call of (op, nbytes): a host barrier first, so no rank's kernel waits out another's
        first-pass host work (JIT). Capture records the launch only, so it needs none."""
        key = (op, nbytes)
        if key in self._seen or torch.cuda.is_current_stream_capturing():
            return
        self._seen.add(key)
        dist.barrier(group=self.group)

    # ------------------------------------------------------------------ admission
    def should_all_reduce(self, x: torch.Tensor) -> bool:
        nb = x.numel() * x.element_size()
        return (
            self.armed
            and "ar" in self.ops
            and nb <= self.max_bytes
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.is_contiguous()
            and 0 < nb <= AR_LIMIT
            and nb % 16 == 0
        )

    def should_all_gather(self, inp: torch.Tensor, out: torch.Tensor) -> bool:
        nb = inp.numel() * inp.element_size()
        return (
            self.armed
            and "ag" in self.ops
            and self.W * nb <= self.max_bytes
            and inp.is_cuda
            and inp.is_contiguous()
            and out.is_contiguous()
            and out.device == inp.device
            and out.numel() * out.element_size() == self.W * nb
            and ((0 < nb <= AG_LIMIT and nb % 8 == 0) or (nb % 16 == 0 and 0 < self.W * nb <= AR_LIMIT))
        )

    def should_reduce_scatter(self, inp: torch.Tensor, out: torch.Tensor) -> bool:
        nb = out.numel() * out.element_size()
        return (
            self.armed
            and "rs" in self.ops
            and self.W * nb <= self.max_bytes
            and inp.dtype == out.dtype == torch.bfloat16
            and inp.is_cuda
            and inp.is_contiguous()
            and out.is_contiguous()
            and out.device == inp.device
            and inp.numel() == self.W * out.numel()
            and nb % 16 == 0
            and 0 < self.W * nb <= AR_LIMIT
        )

    # ------------------------------------------------------------------ ops
    def _args(self, x: torch.Tensor, y: torch.Tensor, n: int, grid: int):
        return (
            x.data_ptr(), y.data_ptr(), n, self.pb.addresses.data_ptr(), self.pb.local, self.rank,
            self.ctl.data_ptr(), grid,
        )  # fmt: skip

    def _go(self, launch, *args, stream) -> None:
        """Run a launch. FlyDSL 0.5 traces a ``@flyc.jit`` launcher on every call before its cache lookup
        (milliseconds a call on the host, on every eager all-gather of a step), so the first call compiles the
        launch's ``CompiledFunction`` (``flyc.compile``, which also runs that call) and later calls take its
        positional fast path (runner._go's form; every launch argument is a runtime value). The self-test makes
        the first call of all six, eagerly at build, so a capture only records the fast path's launch."""
        hit = self._compiled.get(id(launch))
        if hit is not None:
            hit[1](*args, stream)
            return
        import flydsl.compiler as flyc

        compiled = flyc.compile(launch, *args, stream)
        if compiled is not None:  # None: FlyDSL's COMPILE_ONLY mode (nothing ran)
            self._compiled[id(launch)] = (launch, compiled)

    def all_reduce_into(self, x: torch.Tensor, y: torch.Tensor, force: str | None = None) -> None:
        """y := the sum over ranks of x (bf16, contiguous). ``force`` ("os" / "ts"): tests only."""
        nb = x.numel() * x.element_size()
        self._enter("ar", nb)
        stream = torch.cuda.current_stream()
        if (force or ("os" if nb <= self.oneshot_max else "ts")) == "os":
            assert nb <= ONESHOT_LIMIT
            self._go(self._os, *self._args(x, y, nb // 16, oneshot_grid(nb)), stream=stream)
        else:
            self._go(self._ts, *self._args(x, y, nb // 16, min(self.grid_cap, twoshot_grid(nb, self.W))), stream=stream)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        self.all_reduce_into(x, y)
        return y

    def all_gather(self, inp: torch.Tensor, out: torch.Tensor, force: str | None = None) -> None:
        """out := every rank's inp, concatenated in rank order (dim 0). Up to ``AG_LIMIT`` a rank: one hop
        (tagged pairs); above: the flagged big gather (1x the bytes). ``force`` ("ag" / "bg"): tests only."""
        nb = inp.numel() * inp.element_size()
        self._enter("ag", nb)
        stream = torch.cuda.current_stream()
        if (force or ("ag" if nb <= AG_LIMIT and nb % 8 == 0 else "bg")) == "ag":
            self._go(self._ag, *self._args(inp, out, nb // 8, gather_grid(nb)), stream=stream)
        else:
            self._go(self._bg, *self._args(inp, out, nb // 16, min(self.grid_cap, blocked_grid(nb))), stream=stream)

    def should_all_to_all(self, inp: torch.Tensor, out: torch.Tensor) -> bool:
        """Equal-split all_to_all_single on contiguous tensors of any dtype."""
        nb = inp.numel() * inp.element_size()
        return (
            self.armed
            and "a2a" in self.ops
            and nb <= self.max_bytes
            and inp.is_cuda
            and inp.is_contiguous()
            and out.is_contiguous()
            and out.device == inp.device
            and out.numel() * out.element_size() == nb
            and nb % (16 * self.W) == 0
            and 0 < nb <= AR_LIMIT
        )

    def all_to_all(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        """out block q := rank q's inp block ``rank`` (W equal blocks; torch's all_to_all_single)."""
        nb = inp.numel() * inp.element_size() // self.W
        self._enter("a2a", nb)
        self._go(self._a2a, *self._args(inp, out, nb // 16, min(self.grid_cap, blocked_grid(nb))), stream=torch.cuda.current_stream())

    def reduce_scatter(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        """out := the sum over ranks of their inp's block ``rank`` (inp = W blocks of out's size), bf16, the
        all-reduce's numerics."""
        nb = out.numel() * out.element_size()
        self._enter("rs", nb)
        self._go(self._rs, *self._args(inp, out, nb // 16, min(self.grid_cap, blocked_grid(nb))), stream=torch.cuda.current_stream())

    def error_words(self) -> list[int]:
        """The guard's error words (deadline site + 1, peer, fault): all 0 while healthy."""
        from sgl_amd_mono.common import guard

        return [int(self.ctl[w].item()) for w in guard.ERROR_WORDS]

    # ------------------------------------------------------------------ self-test
    def self_test(self) -> bool:
        """Each path twice (both copies of every slot) against the host reference, on inputs every
        rank can rebuild for every peer (seeded by rank)."""
        n_os = 4096 + 8 * 3  # elements: 2 CTAs, a partial one
        n_ts = (min(self.oneshot_max, ONESHOT_LIMIT) + 16 * self.W * 256 * 3) // 2 + 8 * 37
        n_ag = 6000 + 2  # int32 words a rank (8 B units: 3001)
        n_bg = (AG_LIMIT + 16 * 300) // 4  # int32 words a rank: past the one-hop gather, 2 chunks partial
        bad = []
        for it in range(2):
            for name, n, force in (("one-shot", n_os, "os"), ("two-shot", n_ts, "ts")):
                xs = [_bf16_input(n, 1000 * it + q) for q in range(self.W)]
                x = xs[self.rank].to(self.device)
                y = torch.empty_like(x)
                self.all_reduce_into(x, y, force)
                torch.cuda.synchronize(self.device)
                if not torch.equal(y.cpu().view(torch.int16), reference_sum(xs).view(torch.int16)):
                    bad.append(f"{name} all-reduce {n} (round {it})")
            n_rs = 8 * (256 * 3 + 5)  # elements of the output: 4 chunks, a partial one
            xs = [_bf16_input(self.W * n_rs, 3000 + 1000 * it + q) for q in range(self.W)]
            y = torch.empty(n_rs, dtype=torch.bfloat16, device=self.device)
            self.reduce_scatter(xs[self.rank].to(self.device), y)
            torch.cuda.synchronize(self.device)
            want = reference_sum([x[self.rank * n_rs : (self.rank + 1) * n_rs] for x in xs])
            if not torch.equal(y.cpu().view(torch.int16), want.view(torch.int16)):
                bad.append(f"reduce-scatter {n_rs} (round {it})")
            n_a2a = 4 * (256 * 2 + 7)  # int32 words a block: 3 chunks, a partial one
            gs = [_int_input(self.W * n_a2a, 7000 + 1000 * it + q) for q in range(self.W)]
            out = torch.empty(self.W * n_a2a, dtype=torch.int32, device=self.device)
            self.all_to_all(gs[self.rank].to(self.device), out)
            torch.cuda.synchronize(self.device)
            if not torch.equal(out.cpu(), torch.cat([g[self.rank * n_a2a : (self.rank + 1) * n_a2a] for g in gs])):
                bad.append(f"all-to-all {n_a2a * 4} B a block (round {it})")
            for name, n, force in (("all-gather", n_ag, "ag"), ("big all-gather", n_bg, "bg")):
                gs = [_int_input(n, 5000 + 1000 * it + q) for q in range(self.W)]
                out = torch.empty(self.W * n, dtype=torch.int32, device=self.device)
                self.all_gather(gs[self.rank].to(self.device), out, force)
                torch.cuda.synchronize(self.device)
                if not torch.equal(out.cpu(), torch.cat(gs)):
                    bad.append(f"{name} {n * 4} B a rank (round {it})")
        errs = self.error_words()
        if any(errs):
            bad.append(f"guard error words {errs}")
        if bad:
            logger.warning("[AR] xfab self-test failed on rank %d: %s", self.rank, "; ".join(bad))
        return not bad


def _bf16_input(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, generator=g) * 3).to(torch.bfloat16)


def _int_input(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randint(-(1 << 31), (1 << 31) - 1, (n,), generator=g, dtype=torch.int64).to(torch.int32)
    v[::97] = -1  # all ones: must arrive as is (a tagged pair, not a sentinel word)
    v[1::89] = 0
    return v


def code_words(x: torch.Tensor) -> torch.Tensor:
    """x (bf16, even length) as pushed: an all-ones pair word becomes SENT_NAN."""
    w = x.contiguous().view(torch.int32)
    return torch.where(w == -1, torch.full_like(w, SENT_NAN), w).view(torch.bfloat16)


def reference_sum(xs: list[torch.Tensor]) -> torch.Tensor:
    """The kernels' all-reduce on the host: the coded inputs summed in fp32 in rank order, one
    rounding to bf16, coded."""
    acc = None
    for x in xs:
        v = code_words(x.cpu()).float()
        acc = v if acc is None else acc + v
    return code_words(acc.to(torch.bfloat16))
