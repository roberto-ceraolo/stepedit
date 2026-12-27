"""Check the depth drawings: every swap of two depths must fail the scorer and visibly change the top or right
view, and the right part built in the reverse order must pass.

    python scripts/check_depth.py out      # the folder build_limits.py --only depth wrote; needs a display
"""
import json,sys,tempfile,itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
def one(f):
    import numpy as np
    from PIL import Image
    from limits import depth as D; from limits.drawing import draw
    from stepedit.real import load; from stepedit.reward import EditScorer
    from build123d import export_step
    P=json.loads((f/'truth.json').read_text()); s=EditScorer(load(f/'input.step'),load(f/'target.step')); worst=9e9; bad=0; nomesh=0; broken=0; n=0
    im=lambda d:[np.asarray(Image.open(f'{d}/view-{v}.png').convert('L')).astype(int) for v in ('top','right')]
    a=im(f)
    for i,j in itertools.combinations(range(len(P)),2):
        q=D.build(P,(i,j)).solids()
        if len(q)!=1 or not q[0].is_valid or q[0].bounding_box().size.length<100: broken+=1; continue
        q=q[0]
        with tempfile.TemporaryDirectory() as t:
            export_step(q,t+'/x.step')
            try: bad+=s.score(load(Path(t+'/x.step'))).success
            except RuntimeError: nomesh+=1
            n+=1; draw(q,t,78,0,(1900,1500)); b=im(t)
        worst=min(worst,sum(int((abs(x-y)>80).sum()) if x.shape==y.shape else 10**6 for x,y in zip(a,b)))
    with tempfile.TemporaryDirectory() as t:
        export_step(D.build(P[::-1]).solids()[0],t+'/r.step')
        try: same=s.score(load(Path(t+'/r.step'))).success
        except RuntimeError: same='no mesh'
    return f.name,'reversed passes',same,'swaps drawn',n,'unbuildable',broken,'no mesh',nomesh,'prisms',len(P),'swaps passing',bad,'fewest changed pixels',worst
if __name__=='__main__':
    with ProcessPoolExecutor(4) as t:
        for r in t.map(one,sorted(Path(sys.argv[1]).glob('depth[0-9]*-*'))): print(*r,flush=True)
