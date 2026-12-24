"""Exact minimum set cover solver.

Maximal-subset reduction, elements renumbered by rarity, dual-ascent
(fractional packing) and greedy packing lower bounds, greedy incumbents,
then memoised branch-and-bound on the rarest uncovered element with the
dual bound re-optimised on each subproblem. Reads the batch from
/input/<id>.in and writes answers to /output/<id>.out.
"""
import os,sys,math,glob
sys.setrecursionlimit(10000)
PACK=True
GREEDY=6
SORTCAND=True
REASCENT=99  # re-optimise the dual bound at every search node
PASSES=10    # coordinate-ascent passes per re-optimisation
SKIPGAP=2.0  # only when the inherited bound is within this of k

def solve_one(U,masks_in):
    full=(1<<U)-1
    union=0
    for m in masks_in: union|=m
    if union!=full: return -1
    masks=list({m for m in masks_in if m})
    if full in masks: return 1
    masks.sort(key=lambda m:-m.bit_count())
    kept=[]
    for m in masks:
        for k in kept:
            if m|k==k: break
        else: kept.append(m)
    masks=kept; M=len(masks); maxsz=masks[0].bit_count()
    deg=[0]*U
    for m in masks:
        mm=m
        while mm:
            b=mm&-mm; deg[b.bit_length()-1]+=1; mm^=b
    # relabel elements by degree asc
    order=sorted(range(U),key=lambda e:deg[e])
    newpos=[0]*U
    for np,e in enumerate(order): newpos[e]=np
    nmasks=[]
    for m in masks:
        nm=0; mm=m
        while mm:
            b=mm&-mm; nm|=1<<newpos[b.bit_length()-1]; mm^=b
        nmasks.append(nm)
    masks=nmasks
    elem=[[] for _ in range(U)]
    for i,m in enumerate(masks):
        mm=m
        while mm:
            b=mm&-mm; elem[b.bit_length()-1].append(i); mm^=b
    conflict=[0]*U
    for e in range(U):
        cm=0
        for i in elem[e]: cm|=masks[i]
        conflict[e]=cm
    # dual ascent in relabeled order (rarest first)
    start=1.0/maxsz; w=[start]*U; slack=[1.0-m.bit_count()*start for m in masks]
    for _ in range(30):
        gain=0.0
        for e in range(U):
            r=1.0
            for i in elem[e]:
                if slack[i]<r: r=slack[i]
            if r>1e-12:
                w[e]+=r; gain+=r
                for i in elem[e]: slack[i]-=r
        if gain<1e-10: break
    dual_sum=sum(w)
    lb=max(int(math.ceil(dual_sum-1e-9)),(U+maxsz-1)//maxsz)
    # packing lb root
    u=full; pack=0
    while u:
        e=(u&-u).bit_length()-1; pack+=1; u&=~conflict[e]
    if pack>lb: lb=pack
    def greedy(seed):
        uncovered=full; cnt=0; state=seed
        while uncovered:
            best=-1; bk=-1
            for i,m in enumerate(masks):
                g=(m&uncovered).bit_count()
                if not g: continue
                if seed:
                    state=(state*1103515245+12345)&0x7fffffff
                    key=g*1024+(state&511)
                else:
                    key=g*1024-i
                if key>bk: bk=key; best=i
            uncovered&=~masks[best]; cnt+=1
        return cnt
    ub=greedy(0)
    for s in range(1,GREEDY):
        if ub<=lb: break
        g=greedy(s*2654435761&0x7fffffff)
        if g<ub: ub=g
    if ub<=lb: return ub
    memo={}
    def dfs(uncovered,k,wsum,depth=0,wloc=None):
        if not uncovered: return True
        if k==0 or wsum>k+1e-9: return False
        if uncovered.bit_count()>k*maxsz: return False
        if PACK:
            u=uncovered; pack=0
            while u:
                pack+=1
                if pack>k: return False
                u&=~conflict[(u&-u).bit_length()-1]
        prev=memo.get(uncovered)
        if prev is not None and prev>=k: return False
        if depth<=REASCENT and wsum>k-SKIPGAP:
            # re-optimise dual weights on subproblem
            gains=[(m&uncovered).bit_count() for m in masks]
            mg=max(gains)
            if uncovered.bit_count()>k*mg: return False
            start=1.0/mg; w2=[0.0]*U; slack=[1.0-g*start for g in gains]
            elems=[]; mm=uncovered
            while mm:
                b=mm&-mm; elems.append(b.bit_length()-1); mm^=b
            for e2 in elems: w2[e2]=start
            for _ in range(PASSES):
                gain=0.0
                for e2 in elems:
                    r=1.0
                    for i in elem[e2]:
                        if slack[i]<r: r=slack[i]
                    if r>1e-12:
                        w2[e2]+=r; gain+=r
                        for i in elem[e2]: slack[i]-=r
                if gain<1e-10: break
            wsum=sum(w2[e2] for e2 in elems); wloc=w2
            if wsum>k+1e-9: return False
        e=(uncovered&-uncovered).bit_length()-1
        cands=elem[e]
        if SORTCAND:
            scored=[((masks[i]&uncovered).bit_count(),i) for i in cands]
            scored.sort(reverse=True)
            cand_iter=[i for _,i in scored]
        else:
            cand_iter=cands
        for i in cand_iter:
            inter=masks[i]&uncovered
            rw=0.0; rr=inter
            while rr:
                b=rr&-rr; rw+=(wloc or w)[b.bit_length()-1]; rr^=b
            if dfs(uncovered & ~masks[i],k-1,wsum-rw,depth+1,wloc):
                return True
        prev=memo.get(uncovered)
        if prev is None or k>prev: memo[uncovered]=k
        return False
    k=ub-1
    while k>=lb:
        if dfs(full,k,dual_sum):
            ub=k; k-=1
        else: break
    return ub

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
