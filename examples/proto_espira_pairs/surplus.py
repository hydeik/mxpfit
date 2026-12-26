# PROTOTYPE (#120), throwaway: surplus roots under the rules decided in #117 to #119.
# Run from the root of the repository:
#   uv run --no-project --with numpy --with scipy python examples/proto_espira_pairs/surplus.py
# Rules for the degree: best = the smaller error (#118); low = in addition, the
# approximant with sum w = 0 is preferred when it meets eps (decided in #120).
import sys; sys.path.insert(0,'examples/proto_espira_pairs')
from par import setup,T,loew,null,poles
import warnings; warnings.filterwarnings('ignore')
# numpy comes from `uv run --with`, so ty cannot resolve it.
import numpy as np  # ty: ignore[import-not-found]
u=2.2e-16; SQ=np.sqrt
def fit(f,M,eps,var,rule):
    real=not np.iscomplexobj(f); n,F,x,g=setup(f); gm=abs(g).max(); eps=max(eps,100*u)
    ch=np.zeros(n,bool); S=[]; err=abs(g).copy()
    lim=M+2 if real else M+1
    while True:
        k=int(np.where(ch,-1,err).argmax())
        if real:
            c=(n-k)%n; new=1+(c!=k)
            if ch.sum()+new>lim: capped=True;break
            ch[k]=ch[c]=True;S.append(min(k,c)); full,U=T(n,S)
            G=np.array([k for k in range(n//2+1) if not ch[k]]); wt=np.where((n-G)%n==G,1,SQ(2))[:,None]
            re=lambda v:(lambda L:np.vstack([L.real,L.imag]))((loew(v,x,G,full)@U)*wt)
            e1=(np.ones(len(full))@U).real
        else:
            if ch.sum()+1>lim: capped=True;break
            ch[k]=True;S.append(k);full=np.array(S);U=np.eye(len(S),dtype=complex);G=np.where(~ch)[0]
            re=lambda v:loew(v,x,G,full)
            e1=np.ones(len(full),complex)
        R=re(g); m=len(full); Cc=1/(x[~ch][:,None]-x[full][None,:])
        def er(y):
            w=U@y;q=np.zeros(n);q[~ch]=abs(Cc@(w*g[full])/(Cc@w)-g[~ch]);q[~np.isfinite(q)]=np.inf;return q
        cand=[]
        if m<=M+1: y=null(R);cand.append((er(y),y,0))
        if real and m>=2: y=null(R,e1);cand.append((er(y),y,1))
        cand.sort(key=lambda t:t[0].max())
        if rule=='low':
            ok=[t for t in cand if t[2]==1 and t[0].max()<=eps*gm]
            if ok: cand=ok
        err,y,con=cand[0]; capped=False
        if err.max()<=eps*gm: break
        if m>=lim: capped=True;break
    if var=='I':
        w=U@y; D=U.conj().T@np.diag(x[full])@U; e=U.conj().T@np.ones(m); W=w@U
        if real: D,e,W=D.real,e.real,W.real
        a,b,r=poles(D,e,W); o=np.argsort(-r)[:m-1-con]; z=a[o]/b[o]
    else:
        J=np.hstack([re(g),re(F)]); _,s,W=np.linalg.svd(J,full_matrices=False)
        rk=min((s>2*m*u*s[0]).sum(),m-1,M); W=W[:rk]; z=np.linalg.eigvals(np.linalg.pinv(W[:,:m].T)@W[:,m:].T)
    z=z[(n-1)*np.log(abs(z)+1e-300)<700]
    z=np.where(abs(z)<1e-307,u,z)
    return z,capped,m
def solve(z,f):
    n=len(f);k=np.arange(n);l=np.log(z.astype(complex));s=np.maximum(l.real,0)*(n-1)
    if len(z)==0: return np.zeros(0),abs(f).max()/abs(f).max()
    V=np.exp(l[None]*k[:,None]-s);c=np.linalg.lstsq(V,f.astype(complex),rcond=None)[0]
    return abs(c)/abs(f).max(), abs(V@c-f).max()/abs(f).max()
def show(f,M,eps,var,rule):
    try: z,cap,m=fit(f,M,eps,var,rule)
    except Exception as e: return 'ERR '+str(e)[:25]
    c,r=solve(z,f); o=[]
    for t in (eps,):
        kp=c>t; c2,r2=solve(z[kp],f); o.append(f"{kp.sum()}:{r2:.0e}")
    return f"{len(z)}{'*' if cap else ''}:{r:.0e} min {c.min() if len(c) else 0:.0e} -> {o[0]}"
if __name__=='__main__':
    k=np.arange; N=64; ex=lambda q,N=N:np.exp(2j*np.pi*q*k(N)/N); cs=lambda q,N=N:ex(q,N).real
    C={'const(1)':1+0*k(N)*1.,'cos(2)':cs(5),'alt(1)':(-1.)**k(N),'const+.9(2)':1+.9**k(N),'const+cos+.9(4)':1+1e-3*cs(5)+.9**k(N),
       '6 modes(6)':cs(3)+cs(9)+cs(20),'.95+off1e-3(3)':.95**k(N)+cs(5.001),'.95+off1e-9(3)':.95**k(N)+cs(5+1e-9),'N65 const+cos+.9(4)':1+cs(5,65)+.9**k(65),
       'c one(1)':ex(5),'c 3modes+(4)':1+ex(5)+.5j*ex(9)+(.9+.1j)**k(N),'c two adj(2)':ex(5)+ex(6),'neg+const(2)':(-.98)**k(N)+1,'impulse':(k(N)==0)*1.}
    print("terms(*=capped):residual, smallest term size -> after dropping terms <= eps and re-solving")
    for eps in (1e-10,1e-14):
        print('EPS',eps)
        for n,f in C.items(): print(n,*[show(f,12,eps,v,r) for v,r in (('I','best'),('I','low'),('II','low'))],sep=' | ')
    print('TIGHT M'); 
    for n,M in (('const(1)',1),('cos(2)',2),('alt(1)',1),('const+.9(2)',2),('const+cos+.9(4)',4),('6 modes(6)',6),('c one(1)',1),('c two adj(2)',2)):
        print(n,M,*[show(C[n],M,1e-10,v,'low') for v in ('I','II')],sep=' | ')
    print('FUNCTIONS'); F={'sinc':np.sinc(np.linspace(0,1,1024)*10),'x2g':(lambda x:x*x*np.exp(-x*x/2))(np.linspace(0,8,256)),'1/(1+t)':1/(1+np.linspace(0,1,120)),'cgauss':(lambda x:np.exp(-x*x/2+1.3j*x))(np.linspace(-6,6,256))}
    for n,f in F.items():
        for eps in (1e-6,1e-10,1e-14): print(n,eps,*[show(f,40,eps,v,r) for v,r in (('I','best'),('I','low'),('II','low'))],sep=' | ')
    print('NOISE true 5'); rng=np.random.default_rng(1); z=np.array([.95,.99*np.exp(.4j),.99*np.exp(-.4j),np.exp(1.3j),np.exp(-1.3j)]);w=np.array([1,.5+.2j,.5-.2j,.3,.3])
    c=(w*z**k(256)[:,None]).sum(1).real
    for sd in (1e-6,1e-3):
        f=c+sd*rng.standard_normal(256)
        for eps in (1e-10,sd,10*sd): print(sd,eps,*[show(f,20,eps,v,r) for v,r in (('I','best'),('I','low'),('II','low'))],sep=' | ')
