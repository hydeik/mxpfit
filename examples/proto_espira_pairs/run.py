# PROTOTYPE (#118), throwaway. Run from the root of the repository:
#   uv run --no-project --with numpy --with scipy python \
#     examples/proto_espira_pairs/run.py examples/proto_espira_pairs
import sys; sys.path.insert(0,sys.argv[1])
from par import *
import warnings; warnings.filterwarnings('ignore')
sinc=lambda k:np.sinc(k*0.1)  # own scaling
def res(f,M,v,m,npts=None):
    try:
        z,S=espira(f,M,v,m,npts); return f"{len(S)}/{len(z)}/{abs(weights(z,f)-f).max()/abs(f).max():.1e}"
    except Exception as e: return "ERR "+str(e)[:20]
modes=[('I','forced'),('I','constr'),('I','best'),('I','single'),('II','free'),('II','best'),('II','close'),('II','single')]
print("support/roots/residual"); print("case M",*[a+"-"+b for a,b in modes],sep=" | ")
k=np.arange
cases={'sinc1024':np.sinc(np.linspace(0,1,1024)*10),'x2gauss256':(lambda x:x**2*np.exp(-x*x/2))(np.linspace(0,8,256)),'1/(1+t)120':1/(1+np.linspace(0,1,120)),
 'neg64':(-0.98)**k(64)+2*0.9**k(64),'neg65':(-0.98)**k(65)+2*0.9**k(65),'const+.9':1+0.9**k(64)}
for n,f in cases.items():
    for M in ([2,3,4] if n in('neg64','neg65','const+.9') else [4,6,8,10,12,16]): print(n,M,*[res(f,M,*m) for m in modes],sep=" | ")
import par
def tr(f,M,m): espira(f,M,'I',m); return list(par.TR)
print("NOISE: median max-root-error, max, #failed(>0.1*sep)")
rng=np.random.default_rng(1)
sets={'P(prototype)':([.998*np.exp(.21j),.999*np.exp(.25j),.995*np.exp(1.1j),np.exp(2.4j)],[1+.3j,.7+.3j,1.5+.3j,.4+.3j]),
      'A(4 undamped/damped pairs)':([.995*np.exp(.3j),.998*np.exp(.7j),np.exp(1.3j),.999*np.exp(2.1j)],[.5,.4,.3,.6]),
      'B(close to 0 and pi)':([.999*np.exp(.05j),.998*np.exp(.7j),np.exp(1.3j),.999*np.exp(3.05j)],[.5,.4,.3,.6])}
for nm,(z,w) in sets.items():
  z=np.array(z);z=np.concatenate([z,z.conj()]);w=np.array(w);w=np.concatenate([w,w.conj()])
  for N in (200,201,1024):
    for sd in (1e-3,1e-1):
      out=[]
      c=(w[None,:]*z[None,:]**np.arange(N)[:,None]).sum(1).real
      fs=[c+sd*rng.standard_normal(N) for _ in range(20)]
      if N==1024: print('  picks forced',tr(fs[0],8,'forced'),' best',tr(fs[0],8,'best'))
      for v,m in modes:
        E=[]
        for f in fs:
            r,S=espira(f,8,v,'free' if m=='free2' else m,17 if m=='free2' else None)
            E.append(max(abs(r-q).min() for q in z) if len(r) else 9)
        E=np.array(E);out.append(f"{np.median(E):.0e} {E.max():.0e} {(E>.05).sum()}")
      print(nm,N,sd,*out,sep=" | ")

print("odd M in noise: one real root + 2 pairs, M=5")
z=np.array([.95,.99*np.exp(.4j),.99*np.exp(-.4j),np.exp(1.3j),np.exp(-1.3j)]);w=np.array([1,.5+.2j,.5-.2j,.3,.3])
for N in (64,65,1024):
  for sd in (1e-3,1e-2):
    c=(w*z**np.arange(N)[:,None]).sum(1).real;fs=[c+sd*rng.standard_normal(N) for _ in range(20)];out=[]
    for v,m in modes:
        E=np.array([max(abs(espira(f,5,v,m)[0]-q).min() for q in z) for f in fs]);out.append(f"{np.median(E):.0e} {E.max():.0e}")
    print(N,sd,*out,sep=" | ")
