"""Derive the marching-cubes edge and triangle tables of TurboLBM and write src/render/mc/mc_tables.inc.

Python standard library only; deterministic. Usage: python tools/mc_tables.py [--out PATH]

The tables are DERIVED from the 256 corner configurations by rule; no existing table is an input.

Numbering (fixed here, repeated in src/render/mc/mc_tables.hpp)
  Corner c = 0..7 sits at offset (c & 1, (c >> 1) & 1, (c >> 2) & 1) in the dual cell (x fastest).
  A configuration is an 8-bit number: bit c is set when corner c is inside (value >= iso).
  Edge e = 0..11 joins the corners (lower corner first)
    x edges {0,1} {2,3} {4,5} {6,7},  y edges {0,2} {1,3} {4,6} {5,7},  z edges {0,4} {1,5} {2,6} {3,7}.
  Face f = 2 * axis + side (side 0 lower, 1 upper).

Rules
  1. Cut edges: an edge is cut when its end corners differ in state.
  2. Faces: on each cube face with two cut edges the segment joins them; with four cut edges (diagonal face) the
     rule "separate the inside corners" gives one segment around each inside corner (the two cut edges at that corner).
     The rule depends on the four corner states of the face only, so two cubes that share a face cut it alike.
  3. Loops: every cut edge lies in two faces and has one segment end in each; the segments close to loops of cut
     edges. Each loop is spanned by its own disk (so no configuration is ambiguous in the interior).
  4. Triangulation of a loop: a polygon triangulation whose diagonals (chords that are not loop sides) join two cut
     edges that share NO cube face. A diagonal in a cube face would put a surface edge into the face that is not a face
     segment, and the surface would not close with the neighbouring cube. The first admissible triangulation of the
     dynamic programme over sub-polygons is taken (smallest middle vertex first); the loop is started at its lowest
     edge number, running first to the lower neighbour.
  5. Orientation: each loop is oriented so that its triangle normal (right-hand rule along the vertex order, with the
     cut-edge midpoints as vertex positions) points to the outside corners (the side below the iso value). The
     generator refuses to write if a loop has no clear side.

Packing (what mc_tables.inc holds; accessors in mc_tables.hpp are independent of it)
  mc_tri_words[512] (uint32): configuration cfg owns words 2 cfg and 2 cfg + 1, together a 64-bit number (low word
    first) of 16 nibbles. Nibble n = 3 t + k (n = 0..14) holds the cut edge (0..11) of vertex k of triangle t; the
    highest nibble (15) holds the triangle count. Needs 3 * MAXTRI + 1 <= 16, i.e. at most 5 triangles.
  mc_edge_mask[256] (uint16): bit e set when edge e is cut.
  Size on a device: 512 * 4 + 256 * 2 = 2560 bytes (plain: 256 * (12 * 3 + 1) bytes of 8-bit entries plus masks).
"""
import argparse
import hashlib
import sys
from pathlib import Path

CORNER_OFFSET = [(c & 1, (c >> 1) & 1, (c >> 2) & 1) for c in range(8)]
EDGE_CORNER = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]

def edge_of(a, b):
    if a > b:
        a, b = b, a
    return EDGE_CORNER.index((a, b))

def make_faces():
    """Per face: corners and edges in cyclic order; edge[i] joins corner[i] and corner[(i + 1) % 4]."""
    faces = []
    for f in range(6):
        axis, side = divmod(f, 2)
        u, v = (axis + 1) % 3, (axis + 2) % 3
        ub, vb = (0, 1, 1, 0), (0, 0, 1, 1)
        corner = [(side << axis) | (ub[i] << u) | (vb[i] << v) for i in range(4)]
        edge = [edge_of(corner[i], corner[(i + 1) % 4]) for i in range(4)]
        faces.append((corner, edge))
    return faces

FACES = make_faces()

def share_face(e0, e1):
    return any(e0 in edge and e1 in edge for _, edge in FACES)

def cut_mask(cfg):
    m = 0
    for e, (a, b) in enumerate(EDGE_CORNER):
        if ((cfg >> a) & 1) != ((cfg >> b) & 1):
            m |= 1 << e
    return m

def face_segments(cfg):
    segs = []
    for corner, edge in FACES:
        s = [(cfg >> c) & 1 for c in corner]
        cuts = [edge[i] for i in range(4) if s[i] != s[(i + 1) % 4]]
        if len(cuts) == 2:
            segs.append((cuts[0], cuts[1]))
        elif len(cuts) == 4:
            for i in range(4):
                if s[i] == 1:
                    segs.append((edge[(i + 3) % 4], edge[i]))
    return segs

def loops_of(segs):
    nb = {}
    for u, v in segs:
        nb.setdefault(u, []).append(v)
        nb.setdefault(v, []).append(u)
    for e in nb:
        assert len(nb[e]) == 2, "a cut edge must carry exactly two face segment ends"
        nb[e].sort()
    seen, loops = set(), []
    for e0 in sorted(nb):
        if e0 in seen:
            continue
        loop, prev, cur = [], None, e0
        while cur not in seen:
            seen.add(cur)
            loop.append(cur)
            nxt = nb[cur][0] if nb[cur][0] != prev else nb[cur][1]
            prev, cur = cur, nxt
        assert cur == e0, "segments must close to a loop"
        loops.append(loop)
    return loops

def edge_mid(e):
    a, b = EDGE_CORNER[e]
    return tuple((CORNER_OFFSET[a][i] + CORNER_OFFSET[b][i]) / 2.0 for i in range(3))

def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

def orient(loop, cfg):
    """Reverse the loop if its vector area does not point from the inside to the outside corners."""
    p = [edge_mid(e) for e in loop]
    area = [0.0, 0.0, 0.0]
    for i in range(1, len(loop) - 1):
        d1 = [p[i][k] - p[0][k] for k in range(3)]
        d2 = [p[i + 1][k] - p[0][k] for k in range(3)]
        c = cross(d1, d2)
        area = [area[k] + c[k] for k in range(3)]
    grad = [0.0, 0.0, 0.0]
    for e in loop:
        a, b = EDGE_CORNER[e]
        ins, out = (a, b) if (cfg >> a) & 1 else (b, a)
        for k in range(3):
            grad[k] += CORNER_OFFSET[out][k] - CORNER_OFFSET[ins][k]
    d = sum(area[k] * grad[k] for k in range(3))
    if d == 0:
        raise SystemExit("loop of configuration %d has no clear outside" % cfg)
    return loop if d > 0 else loop[::-1]

def triangulate(loop):
    """Triangles (vertex order kept) of a polygon with no diagonal in a cube face; None if none exists."""
    n = len(loop)
    can = [[False] * n for _ in range(n)]
    pick = [[-1] * n for _ in range(n)]
    for i in range(n - 1):
        can[i][i + 1] = True
    for length in range(2, n):
        for i in range(n - length):
            j = i + length
            if not (i == 0 and j == n - 1) and share_face(loop[i], loop[j]):
                continue
            for k in range(i + 1, j):
                if can[i][k] and can[k][j]:
                    can[i][j] = True
                    pick[i][j] = k
                    break
    if not can[0][n - 1]:
        return None
    out, stack = [], [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = pick[i][j]
        out.append((loop[i], loop[k], loop[j]))
        stack.append((k, j))
        stack.append((i, k))
    return out

def derive():
    mask, tris = [], []
    for cfg in range(256):
        mask.append(cut_mask(cfg))
        t = []
        for loop in loops_of(face_segments(cfg)):
            tr = triangulate(orient(loop, cfg))
            if tr is None:
                raise SystemExit("no triangulation without a diagonal in a cube face for a loop of configuration %d" % cfg)
            t.extend(tr)
        tris.append(t)
    return mask, tris

def render(mask, tris):
    max_tri = max(len(t) for t in tris)
    if 3 * max_tri + 1 > 16:
        raise SystemExit("more than 5 triangles in a configuration: the 64-bit packing does not fit")
    words = []
    for t in tris:
        v = len(t) << 60
        for i, tri in enumerate(t):
            for k in range(3):
                v |= tri[k] << (4 * (3 * i + k))
        words.extend([v & 0xFFFFFFFF, v >> 32])
    lines = [
        "#define TURBOLBM_MC_MAX_TRIANGLES %d" % max_tri,
        "#define TURBOLBM_MC_TOTAL_TRIANGLES %d" % sum(len(t) for t in tris),
        "TURBOLBM_MC_DECL(TURBOLBM_MC_U32, mc_tri_words, 512) = {",
    ]
    for i in range(0, 512, 8):
        lines.append("    " + ", ".join("0x%08Xu" % w for w in words[i:i + 8]) + ",")
    lines.append("};")
    lines.append("TURBOLBM_MC_DECL(TURBOLBM_MC_U16, mc_edge_mask, 256) = {")
    for i in range(0, 256, 16):
        lines.append("    " + ", ".join("0x%03Xu" % m for m in mask[i:i + 16]) + ",")
    lines.append("};")
    body = ("\n".join(lines) + "\n").encode("ascii")
    first = ("// Generated by tools/mc_tables.py; SHA-256 of all bytes after this line: %s\n" % hashlib.sha256(body).hexdigest()).encode("ascii")
    return first + body

def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="output path (default: src/render/mc/mc_tables.inc below the repository root)")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else Path(__file__).resolve().parent.parent / "src" / "render" / "mc" / "mc_tables.inc"
    mask, tris = derive()
    data = render(mask, tris)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(data)
    print("%s: %d cut edges, %d triangles, at most %d per configuration" %
          (out, sum(bin(m).count("1") for m in mask), sum(len(t) for t in tris), max(len(t) for t in tris)))
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
