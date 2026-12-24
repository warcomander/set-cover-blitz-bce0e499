"""Exact minimum set cover solver.

Essential-element forcing and maximal-subset reduction, elements
renumbered by rarity, dual-ascent (fractional packing) and greedy
packing lower bounds, greedy incumbents, then memoised branch-and-bound
on the rarest uncovered element with the dual bound re-optimised on
each subproblem. Reads /input/<id>.in, writes /output/<id>.out.
"""
import os,sys,math,glob
sys.setrecursionlimit(10000)

def solve_one(U,masks_in):
    full=(1<<U)-1
    union=0
    for m in masks_in: union|=m
    if union!=full: return -1
    masks=list({m for m in masks_in if m})
    if full in masks: return 1
    # essential forcing + maximal reduction loop
    forced=0; uncovered=full
    while True:
        masks=[m&uncovered for m in masks]
        masks=list({m for m in masks if m})
        masks.sort(key=lambda m:-m.bit_count())
        kept=[]
        for m in masks:
            for k in kept:
                if m|k==k: break
            else: kept.append(m)
        masks=kept
        if not uncovered: return forced
        deg={}
        for m in masks:
            mm=m
            while mm:
                b=mm&-mm; deg[b]=deg.get(b,0)+1; mm^=b
        single=None
        for b,c in deg.items():
            if c==1: single=b; break
        if single is None: break
        for m in masks:
            if m&single:
                uncovered&=~m; forced+=1; break
    # relabel remaining elements by degree asc
    elems_list=[]
    mm=uncovered
    while mm:
        b=mm&-mm; elems_list.append(b.bit_length()-1); mm^=b
    deg=[0]*U
    for m in masks:
        mm=m
        while mm:
            b=mm&-mm; deg[b.bit_length()-1]+=1; mm^=b
    order=sorted(elems_list,key=lambda e:deg[e])
    newpos={}
    for np,e in enumerate(order): newpos[e]=np
    U2=len(order); full=(1<<U2)-1
    nmasks=[]
    for m in masks:
        nm=0; mm=m
        while mm:
            b=mm&-mm; nm|=1<<newpos[b.bit_length()-1]; mm^=b
        nmasks.append(nm)
    masks=tuple(nmasks); M=len(masks)
    maxsz=max(m.bit_count() for m in masks)
    elem=[[] for _ in range(U2)]
    for i,m in enumerate(masks):
        mm=m
        while mm:
            b=mm&-mm; elem[b.bit_length()-1].append(i); mm^=b
    elem=tuple(tuple(x) for x in elem)
    conflict=[]
    for e in range(U2):
        cm=0
        for i in elem[e]: cm|=masks[i]
        conflict.append(cm)
    conflict=tuple(conflict)
    # root dual ascent
    start=1.0/maxsz; w=[start]*U2
    slack=[1.0-m.bit_count()*start for m in masks]
    for _ in range(30):
        gain=0.0
        for e in range(U2):
            r=1.0
            for i in elem[e]:
                if slack[i]<r: r=slack[i]
            if r>1e-12:
                w[e]+=r; gain+=r
                for i in elem[e]: slack[i]-=r
        if gain<1e-10: break
    dual_sum=sum(w)
    lb=max(int(math.ceil(dual_sum-1e-9)),(U2+maxsz-1)//maxsz)
    u=full; pack=0
    while u:
        pack+=1; u&=~conflict[(u&-u).bit_length()-1]
    if pack>lb: lb=pack
    def greedy(seed):
        unc=full; cnt=0; state=seed
        while unc:
            best=-1; bk=-1
            for i,m in enumerate(masks):
                g=(m&unc).bit_count()
                if not g: continue
                if seed:
                    state=(state*1103515245+12345)&0x7fffffff
                    key=g*1024+(state&511)
                else:
                    key=g*1024-i
                if key>bk: bk=key; best=i
            unc&=~masks[best]; cnt+=1
        return cnt
    ub=greedy(0)
    if ub>lb:
        g=greedy(2654435761&0x7fffffff)
        if g<ub: ub=g
    if ub<=lb: return forced+ub
    memo={}
    # local bindings
    _masks=masks; _elem=elem; _conflict=conflict; _maxsz=maxsz; _U=U2
    def dfs(uncovered,k,wsum,wloc):
        if not uncovered: return True
        if k==0 or wsum>k+1e-9: return False
        pc=uncovered.bit_count()
        if pc>k*_maxsz: return False
        if k==1:
            for m in _masks:
                if m&uncovered==uncovered: return True
            return False
        u=uncovered; pack=0
        while u:
            pack+=1
            if pack>k: return False
            u&=~_conflict[(u&-u).bit_length()-1]
        prev=memo.get(uncovered)
        if prev is not None and prev>=k: return False
        if wsum>k-2.0:
            gains=[(m&uncovered).bit_count() for m in _masks]
            mg=max(gains)
            if pc>k*mg: return False
            start=1.0/mg; w2=[0.0]*_U
            slack=[1.0-g*start for g in gains]
            elems=[]; mm=uncovered
            while mm:
                b=mm&-mm; elems.append(b.bit_length()-1); mm^=b
            for e2 in elems: w2[e2]=start
            wsum=pc*start
            for _ in range(10):
                gain=0.0
                for e2 in elems:
                    r=1.0
                    for i in _elem[e2]:
                        if slack[i]<r: r=slack[i]
                    if r>1e-12:
                        w2[e2]+=r; gain+=r
                        for i in _elem[e2]: slack[i]-=r
                wsum+=gain
                if gain<1e-10: break
            wloc=w2
            if wsum>k+1e-9: return False
        e=(uncovered&-uncovered).bit_length()-1
        need=pc-(k-1)*_maxsz
        scored=[]
        for i in _elem[e]:
            g=(_masks[i]&uncovered).bit_count()
            if g>=need: scored.append((g,i))
        scored.sort(reverse=True)
        for g,i in scored:
            inter=_masks[i]&uncovered
            rw=0.0; rr=inter
            while rr:
                b=rr&-rr; rw+=wloc[b.bit_length()-1]; rr^=b
            if wsum-rw<=k-1+1e-9 and dfs(uncovered & ~_masks[i],k-1,wsum-rw,wloc):
                return True
        prev=memo.get(uncovered)
        if prev is None or k>prev: memo[uncovered]=k
        return False
    k=ub-1
    while k>=lb:
        if dfs(full,k,dual_sum,w):
            ub=k; k-=1
        else: break
    return forced+ub

def solve_data(data):
    pos=1; out=[]
    for _ in range(data[0]):
        U=data[pos]; M=data[pos+1]; pos+=2; masks=[]
        for _ in range(M):
            kk=data[pos]; pos+=1; m=0
            for j in range(kk):
                m|=1<<data[pos]; pos+=1
            masks.append(m)
        out.append(str(solve_one(U,masks)))
    return "\n".join(out)+"\n"

def main():
    in_dir=os.environ.get("MAKEFUN_INPUT_DIR","/input")
    out_dir=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
    files=sorted(glob.glob(os.path.join(in_dir,"*.in"))) if os.path.isdir(in_dir) else []
    if files:
        os.makedirs(out_dir,exist_ok=True)
        for path in files:
            data=list(map(int,open(path,"rb").read().split()))
            name=os.path.basename(path)[:-3]+".out"
            with open(os.path.join(out_dir,name),"w") as f:
                f.write(solve_data(data))
    else:
        data=list(map(int,sys.stdin.buffer.read().split()))
        if data:
            sys.stdout.write(solve_data(data))

if __name__=="__main__":
    main()
