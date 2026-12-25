"""cachexfer.py send|recv <dir> <master_addr> <port> [timeout_s]: the one-cache copy of H4 (host TCP over the front-end
NIC, CPU only, no GPU, no fabric). Node 0 ("send") serves ONE tar stream of <dir> (FlyDSL runtime cache, *.lock files
skipped) to the first client and exits; node 1 ("recv") connects (retries until the timeout) and extracts it OVER its own
<dir> (node 0's objects win for every key both hold; keys only node 1 holds are kept and counted).
Prints: XFER send files=<n> bytes=<b> | XFER recv files=<n> bytes=<b> node1_only=<m> digest_n0set=<d>
        XFER FAIL <why>   (exit 1)
digest_n0set = md5 over node 0's file list as node 1 now holds it (== node 0's own digest of the same list by construction;
the s5e step compares the two with xchk.py)."""
import hashlib
import io
import os
import socket
import sys
import tarfile
import time

mode, d, addr, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
to = float(sys.argv[5]) if len(sys.argv) > 5 else 240.0
end = time.time() + to


def files(root):
    out = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            if not f.endswith(".lock"):
                out.append(os.path.relpath(os.path.join(dp, f), root))
    return sorted(out)


def digest(root, names):
    h = hashlib.md5()
    for n in names:
        h.update(n.encode() + b"\0")
        with open(os.path.join(root, n), "rb") as fh:
            h.update(hashlib.md5(fh.read()).digest())
    return h.hexdigest()[:16]


try:
    if mode == "send":
        names = files(d)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for n in names:
                tf.add(os.path.join(d, n), arcname=n, recursive=False)
        data = buf.getvalue()
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", port))
        s.listen(1)
        s.settimeout(max(1.0, end - time.time()))
        c, _ = s.accept()
        c.settimeout(60)
        c.sendall(len(data).to_bytes(8, "big") + data)
        c.close()
        s.close()
        print(f"XFER send files={len(names)} bytes={len(data)} digest_n0set={digest(d, names)}", flush=True)
    else:
        while True:
            try:
                c = socket.create_connection((addr, port), timeout=5)
                break
            except OSError:
                if time.time() > end:
                    raise
                time.sleep(2)
        c.settimeout(60)
        hdr = b""
        while len(hdr) < 8:
            x = c.recv(8 - len(hdr))
            if not x:
                raise OSError("short header")
            hdr += x
        n = int.from_bytes(hdr, "big")
        chunks, got = [], 0
        while got < n:
            x = c.recv(min(1 << 20, n - got))
            if not x:
                raise OSError(f"short stream {got}/{n}")
            chunks.append(x)
            got += len(x)
        c.close()
        mine = set(files(d))
        with tarfile.open(fileobj=io.BytesIO(b"".join(chunks)), mode="r") as tf:
            names = sorted(m.name for m in tf.getmembers() if m.isfile())
            bad = [m for m in names if m.startswith("/") or ".." in m.split("/")]
            if bad:
                raise OSError(f"unsafe member {bad[0]}")
            tf.extractall(d)
        only1 = sorted(mine - set(names))
        print(f"XFER recv files={len(names)} bytes={n} node1_only={len(only1)} digest_n0set={digest(d, names)}", flush=True)
        for m in only1[:10]:
            print(f"XFER node1-only key file: {m}", flush=True)
except (OSError, socket.timeout, tarfile.TarError) as ex:
    print(f"XFER FAIL {type(ex).__name__}: {str(ex)[:120]}", flush=True)
    sys.exit(1)
