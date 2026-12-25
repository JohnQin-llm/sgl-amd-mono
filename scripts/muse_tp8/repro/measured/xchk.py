"""xchk.py <node 0|1> <master_addr> <port> <tag> <value> [timeout_s]: compare one value across the two nodes of an
xlock step (host TCP over the front-end NIC; no GPU, no fabric). Node 0 listens on <port>, node 1 connects (retries
until the timeout). Each side sends "<tag> <value>" and reads the other's.
Prints exactly one line:
  XCHK <tag> OK <value>                      both nodes hold the same value
  XCHK <tag> SPLIT node0=<a> node1=<b>       they differ        (exit 1)
  XCHK <tag> NOPEER <why>                    no answer in time   (exit 2)
The step's failon ERE carries "XCHK .* (SPLIT|NOPEER)". Used for: the one-cache digest (s4w, s5w, s5e) and the TP4
reference digests run on both nodes at once (s4ab*)."""
import socket
import sys
import time

node, addr, port, tag, val = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
to = float(sys.argv[6]) if len(sys.argv) > 6 else 180.0
end = time.time() + to
mine = f"{tag} {val}\n".encode()


def recv_line(c):
    b = b""
    while not b.endswith(b"\n") and time.time() < end:
        x = c.recv(512)
        if not x:
            break
        b += x
    return b.decode(errors="replace").strip()


def report(other):
    parts = other.split(" ", 1)
    if len(parts) != 2 or parts[0] != tag:
        print(f"XCHK {tag} NOPEER bad reply {other[:80]!r}", flush=True)
        sys.exit(2)
    a, b = (val, parts[1]) if node == "0" else (parts[1], val)
    if a == b:
        print(f"XCHK {tag} OK {a}", flush=True)
        sys.exit(0)
    print(f"XCHK {tag} SPLIT node0={a} node1={b}", flush=True)
    sys.exit(1)


try:
    if node == "0":
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", port))
        s.listen(1)
        s.settimeout(max(1.0, end - time.time()))
        c, _ = s.accept()
        c.settimeout(max(1.0, end - time.time()))
        other = recv_line(c)
        c.sendall(mine)
        c.close()
        s.close()
    else:
        while True:
            try:
                c = socket.create_connection((addr, port), timeout=5)
                break
            except OSError:
                if time.time() > end:
                    raise
                time.sleep(2)
        c.settimeout(max(1.0, end - time.time()))
        c.sendall(mine)
        other = recv_line(c)
        c.close()
except (OSError, socket.timeout) as ex:
    print(f"XCHK {tag} NOPEER {type(ex).__name__}: {str(ex)[:80]}", flush=True)
    sys.exit(2)
report(other)
