"""objinfo.py <flydsl_cache_dir>: one TSV line a gfx1250 code object in the cached FlyDSL pkls:
kernel symbol, ELF md5, .text md5, .text bytes, vgpr, sgpr, vgpr_spill, sgpr_spill, scratch (private segment), LDS
(group segment), pkl file. No objdump needed (the AMDGPU metadata note is msgpack, decoded here)."""

import hashlib
import os
import pickle
import re
import struct
import sys


def unescape(s: str) -> bytes:
    out = bytearray()
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            d = s[i + 1]
            if d in '\\"':
                out.append(ord(d))
                i += 2
            elif d == "n":
                out.append(10)
                i += 2
            elif d == "t":
                out.append(9)
                i += 2
            else:
                out.append(int(s[i + 1 : i + 3], 16))
                i += 3
        else:
            out.extend(c.encode("latin-1"))
            i += 1
    return bytes(out)


def sections(elf: bytes):
    shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
    hdrs = []
    for k in range(shnum):
        o = shoff + k * shentsize
        name, typ, flags, addr, off, size = struct.unpack_from("<IIQQQQ", elf, o)
        hdrs.append((name, typ, flags, addr, off, size))
    stro = hdrs[shstrndx][4]
    out = {}
    for name, typ, flags, addr, off, size in hdrs:
        end = elf.index(b"\0", stro + name)
        out[elf[stro + name : end].decode()] = (typ, off, size)
    return out


def mp(b, i):
    """Minimal msgpack decoder: (value, next index)."""
    t = b[i]
    if t <= 0x7F:
        return t, i + 1
    if 0x80 <= t <= 0x8F:
        return _map(b, i + 1, t & 0x0F)
    if 0x90 <= t <= 0x9F:
        return _arr(b, i + 1, t & 0x0F)
    if 0xA0 <= t <= 0xBF:
        n = t & 0x1F
        return b[i + 1 : i + 1 + n].decode(), i + 1 + n
    if t >= 0xE0:
        return t - 0x100, i + 1
    if t == 0xC0:
        return None, i + 1
    if t in (0xC2, 0xC3):
        return t == 0xC3, i + 1
    if t in (0xCC, 0xCD, 0xCE, 0xCF):
        n = {0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}[t]
        return int.from_bytes(b[i + 1 : i + 1 + n], "big"), i + 1 + n
    if t in (0xD0, 0xD1, 0xD2, 0xD3):
        n = {0xD0: 1, 0xD1: 2, 0xD2: 4, 0xD3: 8}[t]
        return int.from_bytes(b[i + 1 : i + 1 + n], "big", signed=True), i + 1 + n
    if t in (0xD9, 0xDA, 0xDB):
        k = {0xD9: 1, 0xDA: 2, 0xDB: 4}[t]
        n = int.from_bytes(b[i + 1 : i + 1 + k], "big")
        return b[i + 1 + k : i + 1 + k + n].decode(), i + 1 + k + n
    if t in (0xC4, 0xC5, 0xC6):
        k = {0xC4: 1, 0xC5: 2, 0xC6: 4}[t]
        n = int.from_bytes(b[i + 1 : i + 1 + k], "big")
        return bytes(b[i + 1 + k : i + 1 + k + n]), i + 1 + k + n
    if t in (0xDC, 0xDD):
        k = 2 if t == 0xDC else 4
        return _arr(b, i + 1 + k, int.from_bytes(b[i + 1 : i + 1 + k], "big"))
    if t in (0xDE, 0xDF):
        k = 2 if t == 0xDE else 4
        return _map(b, i + 1 + k, int.from_bytes(b[i + 1 : i + 1 + k], "big"))
    if t == 0xCA:
        return struct.unpack(">f", b[i + 1 : i + 5])[0], i + 5
    if t == 0xCB:
        return struct.unpack(">d", b[i + 1 : i + 9])[0], i + 9
    raise ValueError(f"msgpack type 0x{t:02x}")


def _arr(b, i, n):
    out = []
    for _ in range(n):
        v, i = mp(b, i)
        out.append(v)
    return out, i


def _map(b, i, n):
    out = {}
    for _ in range(n):
        k, i = mp(b, i)
        v, i = mp(b, i)
        out[k] = v
    return out, i


def kernels_md(elf: bytes, secs):
    typ, off, size = secs[".note"]
    note = elf[off : off + size]
    j = 0
    while j + 12 <= len(note):
        namesz, descsz, ntype = struct.unpack_from("<III", note, j)
        name = note[j + 12 : j + 12 + namesz]
        d0 = j + 12 + ((namesz + 3) & ~3)
        desc = note[d0 : d0 + descsz]
        if name.startswith(b"AMDGPU") and ntype == 32:
            md, _ = mp(desc, 0)
            return md.get("amdhsa.kernels", [])
        j = d0 + ((descsz + 3) & ~3)
    return []


def asm_rows(asm: str, fn: str):
    """(CPUC_ISA builds) the ISA text: md5 of the whole text, md5 of the code lines only (no comments / blank lines),
    and the resources from the kernel descriptor and the metadata block."""
    code = []
    for ln in asm.splitlines():
        t = ln.split(";", 1)[0].rstrip()
        if t.strip():
            code.append(t)
    full = hashlib.md5(asm.encode()).hexdigest()[:12]
    cmd5 = hashlib.md5("\n".join(code).encode()).hexdigest()[:12]
    ninst = sum(1 for t in code if t.startswith("\t") and not t.lstrip().startswith("."))

    def md(key):
        m = re.findall(r"^\s*" + re.escape(key) + r":\s*(\S+)", asm, re.M)
        return m[0] if m else "?"

    def kd(key):
        m = re.findall(r"^\s*" + re.escape(key) + r"\s+(\S+)", asm, re.M)
        return m[0] if m else "?"

    names = re.findall(r"^\s*\.globl\s+(\S+)", asm, re.M)
    return [
        "\t".join(
            str(x)
            for x in (
                name, full, cmd5, ninst, md(".vgpr_count"), md(".sgpr_count"), md(".vgpr_spill_count"),
                md(".sgpr_spill_count"), kd(".amdhsa_private_segment_fixed_size"), kd(".amdhsa_group_segment_fixed_size"),
                fn,
            )  # fmt: skip
        )
        for name in names
    ]


def main():
    rows = []
    for root, _, fs in os.walk(sys.argv[1]):
        for fn in sorted(fs):
            if not fn.endswith(".pkl"):
                continue
            o = pickle.load(open(os.path.join(root, fn), "rb"))
            text = getattr(o, "_ir_text", "")
            for m in re.finditer(r'assembly = "((?:[^"\\]|\\.)*)"', text):
                asm = unescape(m.group(1)).decode("latin-1")
                rows.extend(asm_rows(asm, fn))
            for m in re.finditer(r'bin = "((?:[^"\\]|\\.)*)"', text):
                elf = unescape(m.group(1))
                if not elf.startswith(b"\x7fELF"):
                    continue
                secs = sections(elf)
                typ, off, size = secs[".text"]
                tmd5 = hashlib.md5(elf[off : off + size]).hexdigest()[:12]
                emd5 = hashlib.md5(elf).hexdigest()[:12]
                for k in kernels_md(elf, secs):
                    rows.append(
                        "\t".join(
                            str(x)
                            for x in (
                                k.get(".name"), emd5, tmd5, size, k.get(".vgpr_count"), k.get(".sgpr_count"),
                                k.get(".vgpr_spill_count"), k.get(".sgpr_spill_count"),
                                k.get(".private_segment_fixed_size"), k.get(".group_segment_fixed_size"), fn,
                            )  # fmt: skip
                        )
                    )
    print("name\tobj_md5\tcode_md5\ttext_bytes_or_insts\tvgpr\tsgpr\tvspill\tsspill\tscratch\tlds\tpkl")
    for r in sorted(rows):
        print(r)


if __name__ == "__main__":
    main()
