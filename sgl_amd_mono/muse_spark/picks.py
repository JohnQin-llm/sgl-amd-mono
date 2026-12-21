# SPDX-License-Identifier: Apache-2.0
"""Routing log for the K3 work (``SGLANG_AMD_MONO_MUSE_PICKS=<path prefix>``, eager steps only): every layer's
picks as K2 routed them (``runner.ids``, the global expert ids every rank computes alike), rank 0 writing
``<prefix>.npz`` (``ids`` uint8 [steps, layers, MAX_ROWS, TOP_K], 255 where a layer did not run K2 or a row is
padding; ``ctx`` int32 [steps] (the first request's length); ``rows`` int16 [steps] (live rows)) and
``<prefix>.csv`` (a row a (step, layer): picks and distinct experts a rank under EP) every ``DUMP`` steps."""

import os

import numpy as np
import torch

PATH = os.environ.get("SGLANG_AMD_MONO_MUSE_PICKS", "")
DUMP = 50
MAX_ROWS = 16


class PickLog:
    def __init__(self, n_layers: int, rank: int, npes: int, experts: int):
        self.n, self.rank, self.npes, self.local = n_layers, rank, npes, experts // npes
        self.buf = None
        self.ids, self.ctx, self.rows = [], [], []

    def layer(self, i: int, ids: torch.Tensor) -> None:
        if self.buf is None:
            self.buf = torch.full((self.n, MAX_ROWS, ids.shape[1]), 255, dtype=torch.uint8, device=ids.device)
        self.buf[i, : ids.shape[0]].copy_(ids)

    def step(self, forward_batch, rows: int) -> None:
        if self.buf is None:
            return
        live = (forward_batch.out_cache_loc[:rows] > 0).cpu()
        b = self.buf.cpu().numpy().copy()  # (a CPU buffer would share its storage)
        b[:, rows:] = 255
        b[:, :rows][:, ~live.numpy()] = 255
        self.ids.append(b)
        self.ctx.append(int(forward_batch.seq_lens[0]))
        self.rows.append(int(live.sum()))
        self.buf.fill_(255)
        if self.rank == 0 and len(self.ids) % DUMP == 0:
            self.dump()

    def dump(self) -> None:
        ids = np.stack(self.ids)
        np.savez_compressed(PATH + ".npz", ids=ids, ctx=np.asarray(self.ctx, np.int32), rows=np.asarray(self.rows, np.int16))
        with open(PATH + ".csv", "w") as f:
            f.write("step,layer,ctx,rows," + ",".join(f"picks_r{r}" for r in range(self.npes)))
            f.write("," + ",".join(f"distinct_r{r}" for r in range(self.npes)) + "\n")
            for s in range(ids.shape[0]):
                for i in range(ids.shape[1]):
                    v = ids[s, i].reshape(-1)
                    v = v[v != 255].astype(np.int64)
                    if v.size == 0:
                        continue
                    owner = v // self.local
                    picks = [int((owner == r).sum()) for r in range(self.npes)]
                    distinct = [len(set(v[owner == r].tolist())) for r in range(self.npes)]
                    f.write(f"{s},{i},{self.ctx[s]},{self.rows[s]}," + ",".join(map(str, picks + distinct)) + "\n")
