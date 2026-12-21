import numpy as np, struct, sys
F=np.float32
def hx(v):
    v=float(F(v))
    if v==0.0: return '0.0f'
    s=v.hex()
    m,e=s.split('p')
    sign='-' if m.startswith('-') else ''
    m=m.lstrip('-')
    mant=m.split('.')[1].rstrip('0')
    assert len(mant)<=6, s
    return f"{sign}0x1{'.'+mant if mant else ''}p{e}f" if True else ''
out=[]
rng=np.random.default_rng(11)
P0=rng.uniform(0,16,(24,3)); Fp=rng.normal(0,1e-4,(24,3)).astype(F)
idx=np.floor(P0).astype(np.int64); off=(P0-idx).astype(F)
assert (off<1).all()
rows=[]
for p in range(24):
    rows.append("    {{%d, %d, %d}, {%s, %s, %s}, {%s, %s, %s}}"%(idx[p][0],idx[p][1],idx[p][2],hx(off[p][0]),hx(off[p][1]),hx(off[p][2]),hx(Fp[p][0]),hx(Fp[p][1]),hx(Fp[p][2])))
p4="// P4 sample: {index x, y, z, offset x, y, z, force x, y, z} per particle, in order (index cell and FP32 offset of the float64 position)\ninline const SampleRow kP4Sample[24] = {\n"+",\n".join(rows)+"};\n"
rng=np.random.default_rng(3)
rng.random(200000)
for _ in range(4): rng.random((50000,3))
names=['phi2','phi3','phi4','phi4p']; ns=[480,3840,3840,3840]
p6=""
for k,(nm,n) in enumerate(zip(names,ns)):
    f=rng.standard_normal((n,3)).astype(F)
    if nm=='phi3':
        for _ in range(4):
            for _ in range(30): rng.integers(0,12,3)
    vals=",".join(hx(v) for v in f.reshape(-1))
    items=[hx(v) for v in f.reshape(-1)]
    lines=[]
    for i in range(0,len(items),6): lines.append("    "+", ".join(items[i:i+6]))
    p6+=f"inline const float kP6Forces_{nm}[{3*n}] = {{\n"+",\n".join(lines)+"};\n"
open(sys.argv[1],'w').write(
"// Samples P4 and P6 drawn with numpy default_rng in float64 and rounded to FP32. Generated, ASCII, hex floats.\n"
"// P4: default_rng(11); positions uniform(0, 16, (24, 3)); forces normal(0, 1e-4, (24, 3)) rounded to FP32; index = floor, offset = FP32(position - index).\n"
"// P6: forces of default_rng(3), after random(200000), four random((50000, 3)) (part 2) and, in kernel order phi2, phi3, phi4, phi4', one standard_normal((n, 3)) rounded to FP32\n"
"//     (n = 480, 3840, 3840, 3840; the 3-bin search of phi3 draws 4 x 30 integers(0, 12, 3) after phi3's forces); particle q of kernel k takes row q, in the creation order of p6_set (tests/common/m48_oracle.hpp).\n"
"#pragma once\n\nnamespace turbolbm::test::m48 {\n\nstruct SampleRow { int i[3]; float s[3]; float F[3]; };\n\n"+p4+"\n"+p6+"\n}  // namespace turbolbm::test::m48\n")
