"""PROTOTYPE (#118), throwaway: ESPIRA for real samples, with switches for how
pairs of support points and the degree of the approximant are treated.

Modes: forced  0 or N/2 as the last point when one place is left (as in #115)
       constr  sum w = 0 only at M + 2 points
       even    an even degree in every step
       best    both degrees in every step, the smaller error wins (decided)
       short   stop when a pair does not fit;  free  no constraint at all
       single  one point at a time, complex arithmetic
       close   selection as in single, then closed under conjugation (II only)
"""
# numpy and scipy come from `uv run --with`, so ty cannot resolve them.
import numpy as np  # ty: ignore[import-not-found]
SQ=np.sqrt
TR=[]
def setup(f):
    n=len(f); F=np.fft.fft(f); x=np.exp(2j*np.pi*np.arange(n)/n); g=F*x.conj(); return n,F,x,g
def T(n,S):  # S list of reps; unitary over full list
    full=[];cols=[]
    for k in S:
        c=(n-k)%n
        full.append(k)
        if c!=k: full.append(c)
    m=len(full);U=np.zeros((m,m),complex);i=0
    for k in S:
        if (n-k)%n==k: U[i,i]=1;i+=1
        else:
            U[i,i]=U[i+1,i]=1/SQ(2);U[i,i+1]=1j/SQ(2);U[i+1,i+1]=-1j/SQ(2);i+=2
    return np.array(full),U
def loew(v,x,G,S): return (v[G][:,None]-v[S][None,:])/(x[G][:,None]-x[S][None,:])
def null(L,e=None):
    if e is None: return np.linalg.svd(L,full_matrices=False)[2][-1].conj()
    # minimise |L y| subject to e.y=0, |y|=1
    Q=np.linalg.svd(e.conj()[None,:])[2][1:].conj().T if np.iscomplexobj(e) else np.linalg.svd(e[None,:])[2][1:].T
    return Q@null(L@Q)
def poles(D,e,wt):
    from scipy.linalg import eig  # ty: ignore[import-not-found]
    n=len(e);A=np.zeros((n+1,n+1),D.dtype);A[0,1:]=wt;A[1:,0]=e;A[1:,1:]=D;B=np.eye(n+1);B[0,0]=0
    a,b=eig(A,B,right=False,homogeneous_eigvals=True)
    r=abs(b)/(abs(a)+abs(b)); return a,b,r
def espira(f,M,var,mode,npts=None):
    """mode: forced | constr | short | free | single"""
    TR.clear(); n,F,x,g=setup(f); err=abs(g).copy(); ch=np.zeros(n,bool); S=[];cnt=0
    tgt=npts or M+1
    if mode in('constr','free','even','best') and tgt%2==1 : tgt_pairs=tgt+1
    else: tgt_pairs=tgt
    if mode in('single','close'):
        idx=[]
        while len(idx)<tgt:
            e=np.where(ch,-1,err);k=int(e.argmax());idx.append(k);ch[k]=True
            G=np.where(~ch)[0];w=null(loew(g,x,G,idx));C=1/(x[G][:,None]-x[idx][None,:])
            err=np.zeros(n);err[G]=abs(C@(w*g[idx])/(C@w)-g[G])
        S=np.array(idx);U=np.eye(len(S),dtype=complex)
        full=S;G=np.where(~ch)[0];UG=None
        if mode=='close':
            R_=sorted({int(min(k,(n-k)%n)) for k in S})
            for k in R_: ch[k]=ch[(n-k)%n]=True
            full,U=T(n,R_);G=np.array([k for k in range(n//2+1) if not ch[k]])
    else:
        selfc=[0]+([n//2] if n%2==0 else [])
        while True:
            left=tgt-cnt
            if left<=0:break
            e=np.where(ch,-1,err)
            if left==1:
                if mode=='short':break
                if mode=='forced':
                    c=[k for k in selfc if not ch[k]]
                    if not c:break
                    k=max(c,key=lambda k:err[k])
                else: k=int(e.argmax())   # pair allowed: one over
            else:k=int(e.argmax())
            c=(n-k)%n;ch[k]=ch[c]=True;S.append(min(k,c));cnt+=1+(c!=k)
            full,U=T(n,S);G=np.array([k for k in range(n//2+1) if not ch[k]]);Gf,UG=T(n,list(G))
            # real loewner via half rows, weighting sqrt2
            L=loew(g,x,G,full)@U; wgt=np.where((n-G)%n==G,1,SQ(2))[:,None];R=np.vstack([(L*wgt).real,(L*wgt).imag])
            over=cnt-(M+1)
            e1=(U.T@np.ones(len(full))).real if False else (np.ones(len(full))@U).real
            TR.append((k,cnt))
            con=(mode=='constr' and over==1 and var=='I') or (mode=='even' and cnt%2==0)
            y=null(R, e1 if con else None)
            C=1/(x[~ch][:,None]-x[full][None,:])
            def er(y):
                w=U@y;q=np.zeros(n);q[~ch]=abs(C@(w*g[full])/(C@w)-g[~ch]);return q
            err=er(y);w=U@y
            if mode=='best' and cnt>=2:
                q=er(null(R,e1))
                if q.max()<err.max(): err=q
    if mode in('even','best') and var=='I':
        y=null(R, e1 if len(full)==M+2 else None); w=U@y
    if var=='I':
        if mode=='single': a,b,r=poles(np.diag(x[full]),np.ones(len(full),complex),w)
        else:
            D=(U.conj().T@np.diag(x[full])@U).real;e=(U.conj().T@np.ones(len(full))).real;wt=(w@U).real
            a,b,r=poles(D,e,wt)
        ncon = 1 if (mode in('constr','even','best') and len(full)==M+2) else 0
        k=len(full)-1-ncon;o=np.argsort(-r)[:k];z=a[o]/b[o]
    else:
        if mode=='single':J=np.hstack([loew(g,x,G,full),loew(F,x,G,full)])
        else:
            wgt=np.where((n-G)%n==G,1,SQ(2))[:,None];h=lambda v:(loew(v,x,G,full)@U)*wgt
            J=np.hstack([h(g),h(F)]);J=np.vstack([J.real,J.imag])
        W=np.linalg.svd(J,full_matrices=False)[2][:M];m=len(full)
        z=np.linalg.eigvals(np.linalg.pinv(W[:,:m].T)@W[:,m:].T)
    z=z[(n-1)*np.log(np.abs(z)+1e-300)<700]
    return z,full
def weights(z,f):
    n=len(f);k=np.arange(n);l=np.log(z.astype(complex)+0j);s=np.maximum(l.real,0)*(n-1)
    V=np.exp(l[None,:]*k[:,None]-s);w=np.linalg.lstsq(V,f.astype(complex),rcond=None)[0];return V@w
