"""Exact minimum set cover solver.

Maximal-subset reduction and essential-element forcing, elements
renumbered by rarity, then ascending decision search (k = lower bound,
lower bound+1, ...) branch-and-bound on the rarest uncovered element.

State is packed into one big integer with a 16-bit field per subset:
low byte = gain (uncovered elements covered) biased by +128, high
byte = dual weight sum over uncovered elements (integer dual ascent,
scale 64).  Removing an element subtracts one precomputed packed
increment, so gains, dual sums and candidate weights are all read
from the packed state.  At every node the dual is re-optimised, but
only elements not covered by any tight subset can rise; tight subsets
are found with SWAR byte-parallel comparisons on the packed state,
so most nodes skip the ascent scan entirely.  Failed uncovered masks
are memoised.  Reads $MAKEFUN_INPUT_DIR/*.in (fallback /input),
writes matching .out files; with no input files, stdin -> stdout.
"""
import os

_ONES64 = 0
for _i in range(64):
    _ONES64 |= 1 << (_i << 4)
_S = 64


def solve_one(U, masks_in):
    if U == 0:
        return 0
    full = (1 << U) - 1
    union = 0
    for m in masks_in:
        union |= m
    if union != full:
        return -1
    masks = list({m for m in masks_in if m})
    if full in masks:
        return 1
    forced = 0
    uncovered = full
    sizes = None
    # maximal-subset reduction + essential forcing
    while True:
        sizes = [m.bit_count() for m in masks]
        maxsz = max(sizes)
        if maxsz > min(sizes):
            es = [0] * U
            for i, m in enumerate(masks):
                if sizes[i] == maxsz:
                    bit = 1 << i
                    mm = m
                    while mm:
                        b = mm & -mm
                        es[b.bit_length() - 1] |= bit
                        mm ^= b
            keep = []
            ksizes = []
            for i, m in enumerate(masks):
                if sizes[i] == maxsz:
                    keep.append(m)
                    ksizes.append(sizes[i])
                    continue
                inter = -1
                mm = m
                while mm:
                    b = mm & -mm
                    inter &= es[b.bit_length() - 1]
                    mm ^= b
                    if not inter:
                        break
                if not inter:
                    keep.append(m)
                    ksizes.append(sizes[i])
            masks = keep
            sizes = ksizes
        deg = [0] * U
        sole = [-1] * U
        for i, m in enumerate(masks):
            mm = m
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                deg[e] += 1
                sole[e] = i
                mm ^= b
        fset = set()
        mm = uncovered
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            mm ^= b
            if deg[e] == 1:
                fset.add(sole[e])
        if not fset:
            break
        for i in fset:
            if masks[i] & uncovered:
                uncovered &= ~masks[i]
                forced += 1
        if not uncovered:
            return forced
        masks = list({m & uncovered for m in masks if m & uncovered})
    # renumber elements by rarity (rarest = lowest bit); build elem/Pg
    elems = []
    mm = uncovered
    while mm:
        b = mm & -mm
        elems.append(b.bit_length() - 1)
        mm ^= b
    order = sorted(elems, key=deg.__getitem__)
    pos = [0] * U
    for np, e in enumerate(order):
        pos[e] = np
    U2 = len(order)
    full = (1 << U2) - 1
    M = len(masks)
    maxsz = max(sizes)
    elem = [[] for _ in range(U2)]
    Pg = [0] * U2
    nmasks = []
    for i, m in enumerate(masks):
        bit = 1 << (i << 4)
        nm = 0
        mm = m
        while mm:
            b = mm & -mm
            e = pos[b.bit_length() - 1]
            nm |= 1 << e
            elem[e].append(i)
            Pg[e] |= bit
            mm ^= b
        nmasks.append(nm)
    masks = tuple(nmasks)
    elem = tuple(tuple(x) for x in elem)
    Pg = tuple(Pg)
    # root dual ascent, one pass, rare elements first
    w0 = _S // maxsz
    w = [w0] * U2
    sums = [sz * w0 for sz in sizes]
    wsum = w0 * U2
    for e in range(U2):
        mx = 0
        for i in elem[e]:
            si = sums[i]
            if si > mx:
                mx = si
        r = _S - mx
        if r > 0:
            w[e] += r
            wsum += r
            for i in elem[e]:
                sums[i] += r
    lb = (wsum + _S - 1) // _S
    c = (U2 + maxsz - 1) // maxsz
    if c > lb:
        lb = c
    # greedy packing lower bound (pairwise-conflicting elements)
    u = full
    pack = 0
    while u:
        pack += 1
        e = (u & -u).bit_length() - 1
        cm = 0
        for i in elem[e]:
            cm |= masks[i]
        u &= ~cm
    if pack > lb:
        lb = pack
    ONES = _ONES64 & ((1 << (M << 4)) - 1)
    P16 = tuple(Pg[e] * (1 + (w[e] << 8)) for e in range(U2))
    packed0 = (128 * ONES) + sum(P16)
    # greedy upper bound on packed gains
    unc = full
    packed = packed0
    ub = 0
    while unc:
        gb = packed.to_bytes(M << 1, 'little')[0::2]
        i = gb.index(max(gb))
        inter = masks[i] & unc
        unc &= ~masks[i]
        ub += 1
        mm = inter
        while mm:
            b = mm & -mm
            packed -= P16[b.bit_length() - 1]
            mm ^= b
    if ub <= lb:
        return forced + ub
    HIGHS = (0x80 << 8) * ONES
    GAINH = 0x80 * ONES
    TIGHT_ADD = ((255 - _S) << 8) * ONES
    TIGHT_XOR = (0xFF << 8) * ONES
    TIGHT_SUB = (1 << 8) * ONES
    TONES = [t * ONES for t in range(U2 + 1)]
    memo = {}

    def dfs(unc, k, ws, packed, pc, w, P16,
            _masks=masks, _elem=elem, _Pg=Pg, _M=M, _maxsz=maxsz,
            _ONES=ONES, _GAINH=GAINH, _HIGHS=HIGHS, _TA=TIGHT_ADD,
            _TX=TIGHT_XOR, _TS=TIGHT_SUB, _TONES=TONES, _memo=memo):
        if not unc:
            return True
        if ws > k * 64:
            return False
        # some subset must cover at least ceil(pc/k) uncovered elements
        if not ((packed - _TONES[(pc + k - 1) // k]) & _GAINH):
            return False
        if k == 1:
            return True
        prev = _memo.get(unc)
        if prev is not None and prev >= k:
            return False
        gb = packed.to_bytes(_M << 1, 'little')
        # dual re-optimise: only elements in no tight subset can rise
        y = (packed + _TA) ^ _TX
        z = (y - _TS) & ~y & _HIGHS
        blocked = 0
        while z:
            b = z & -z
            blocked |= _masks[(b.bit_length() >> 4) - 1]
            z ^= b
        cand_e = unc & ~blocked
        sums2 = None
        if cand_e:
            sums2 = list(gb[1::2])
            w2 = w[:]
            ws2 = ws
            raised = []
            mm = cand_e
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                mm ^= b
                if (blocked >> e) & 1:
                    continue
                mx = 0
                for i in _elem[e]:
                    si = sums2[i]
                    if si > mx:
                        mx = si
                r = 64 - mx
                if r > 0:
                    w2[e] += r
                    ws2 += r
                    raised.append((e, r))
                    if ws2 > k * 64:
                        _memo[unc] = k
                        return False
                    for i in _elem[e]:
                        sums2[i] += r
                        if sums2[i] >= 64:
                            blocked |= _masks[i]
            if raised:
                P16 = list(P16)
                for e, r in raised:
                    packed += (r << 8) * _Pg[e]
                    P16[e] = _Pg[e] * (1 + (w2[e] << 8))
                w = w2
                ws = ws2
        e = (unc & -unc).bit_length() - 1
        need = pc - (k - 1) * _maxsz
        lim = (k - 1) * 64
        cand = []
        for i in _elem[e]:
            g = gb[i << 1] - 128
            rw = sums2[i] if sums2 is not None else gb[(i << 1) + 1]
            if g >= need and ws - rw <= lim:
                cand.append((((rw << 6) + g) << 6) | i)
        cand.sort(reverse=True)
        for ci in cand:
            i = ci & 63
            g = gb[i << 1] - 128
            if g >= pc:
                return True
            cu = unc & ~_masks[i]
            prev = _memo.get(cu)
            if prev is not None and prev >= k - 1:
                continue
            p2 = packed
            mm = _masks[i] & unc
            while mm:
                b = mm & -mm
                p2 -= P16[b.bit_length() - 1]
                mm ^= b
            if k == 2:
                if (p2 - _TONES[pc - g]) & _GAINH:
                    return True
            elif dfs(cu, k - 1, ws - (sums2[i] if sums2 is not None
                                      else gb[(i << 1) + 1]),
                     p2, pc - g, w, P16):
                return True
        prev = _memo.get(unc)
        if prev is None or k > prev:
            _memo[unc] = k
        return False

    for k in range(lb, ub):
        if dfs(full, k, wsum, packed0, U2, w, P16):
            return forced + k
    return forced + ub


_BIT = [1 << e for e in range(64)]


def solve_data(data):
    if not data:
        return ""
    pos = 1
    out = []
    out_append = out.append
    bit = _BIT
    for _ in range(data[0]):
        U = data[pos]
        M = data[pos + 1]
        pos += 2
        masks = []
        masks_append = masks.append
        for _ in range(M):
            kk = data[pos]
            pos += 1
            m = 0
            for _ in range(kk):
                m |= bit[data[pos]]
                pos += 1
            masks_append(m)
        out_append(str(solve_one(U, masks)))
    return "\n".join(out) + ("\n" if out else "")


def _read_all(fd):
    chunks = []
    while True:
        chunk = os.read(fd, 1 << 20)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if files:
        os.makedirs(out_dir, exist_ok=True)
        for fn in files:
            fd = os.open(os.path.join(in_dir, fn), os.O_RDONLY)
            raw = _read_all(fd)
            os.close(fd)
            data = list(map(int, raw.split()))
            fd = os.open(os.path.join(out_dir, fn[:-3] + ".out"),
                         os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.write(fd, solve_data(data).encode())
            os.close(fd)
    else:
        raw = _read_all(0)
        if raw.split():
            os.write(1, solve_data(list(map(int, raw.split()))).encode())


if __name__ == "__main__":
    main()
    os._exit(0)
