#!/usr/bin/env python3
"""Independent finite checks and experiments for standalone research/Sparse stochastic-block-model Procrustes truncation.

Python 3.9+, Windows/macOS/Linux. No network, subprocess, or platform-specific
resource APIs. All arrays are bounded; --max-n cannot exceed 4096. Numerical
experiments are evidence, never proofs of asymptotic assertions.
"""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import itertools
import json
import math
import platform
import sys
import time
import threading
from decimal import Decimal, localcontext
from fractions import Fraction as Fq
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import psutil  # Optional, portable RSS measurement; not required to verify.
except ImportError:
    psutil = None

ROOT = Path(__file__).resolve().parent
LOG = []
CHECKS = 0


def emit(s):
    LOG.append(str(s))
    print(s, flush=True)


def check(ok, label):
    global CHECKS
    if not bool(ok):
        raise AssertionError(label)
    CHECKS += 1


def coefficient(r):
    """Coefficient of x**r in 2(1-sqrt(1-x)), exactly."""
    return Fq(math.comb(2*r-2, r-1), r * 4**(r-1))


def scalar_tail(x, r):
    """Positive-term evaluation: avoids catastrophic cancellation."""
    if x == 0:
        return 0.0
    term = float(coefficient(r+1)) * x**(r+1)
    total = term
    m = r + 1
    for _ in range(20000):
        term *= x * (2*m-1)/(2*m+2)
        total += term
        m += 1
        if term <= max(1e-300, total*2e-16):
            return total
    raise ArithmeticError("Taylor tail convergence too slow")


def mm(*arrays):
    """Small dense products without platform BLAS floating-point flag artifacts."""
    result = arrays[0]
    for array in arrays[1:]:
        result = np.einsum('ij,jk->ik', result, array, optimize=False)
    return result


def exact_moments(sizes, B, rho):
    """Independent closed forms, using rational arithmetic if supplied."""
    K = len(sizes)
    n = sum(sizes)
    p = [[rho*B[a][b] for b in range(K)] for a in range(K)]
    v = [[p[a][b]*(1-p[a][b]) for b in range(K)] for a in range(K)]
    h = [[v[a][b]*(1-2*p[a][b])**2 for b in range(K)] for a in range(K)]
    mu = sum(sizes[a]*v[a][b] for a in range(K) for b in range(K))
    wedge = 2*sum(sizes[a]*(1-Fq(1,sizes[b]))*v[a][b]**2
                  for a in range(K) for b in range(K))
    linear = sum((2-Fq(1,sizes[a]))*h[a][a] for a in range(K))
    linear += sum(Fq((sizes[a]+sizes[b])**2,sizes[a]*sizes[b])*h[a][b]
                  for a in range(K) for b in range(a+1,K))
    return mu, wedge+linear, wedge, linear


def block_parameters(sizes, B):
    sizes = np.asarray(sizes)
    n = int(sum(sizes))
    pi = sizes/n
    Dhalf = np.diag(np.sqrt(pi))
    M = mm(Dhalf, B, Dhalf)
    R = np.diag(np.sum(B*pi[None,:],axis=1))
    inv = np.linalg.inv(M)
    G = mm(inv,R,inv)
    C = np.trace(mm(M,M,G,G))/4
    kappa = 2*np.sum(pi[:,None]*B**2)
    return M, R, G, C, kappa


def population_frame(sizes):
    labels = np.repeat(np.arange(len(sizes)), sizes)
    frame = np.zeros((sum(sizes),len(sizes)))
    frame[np.arange(sum(sizes)),labels] = 1/np.sqrt(np.asarray(sizes)[labels])
    return labels, frame


def geometry(frame, empirical, weight, rmax=3):
    """Compute directly in ambient coordinates and independently from angles."""
    cross = mm(empirical.T,frame)
    left, singular, right = np.linalg.svd(cross)
    W = mm(left,right)
    aligned = mm(empirical,W)
    C = mm(frame.T,aligned)
    # Obtain eigenvectors of C from cross = L diag(s) Rt.
    Q = right.T
    singular = np.clip(singular,0,1)
    x = np.maximum(0,(1-singular)*(1+singular))
    delta = mm(Q*(1-singular),Q.T)
    X = mm(Q*x,Q.T)
    H = mm(weight,weight)
    diagonal_weight = np.diag(mm(Q.T,H,Q))
    direct = float(np.linalg.norm(mm(aligned-frame,weight),"fro")**2)
    formula = float(2*np.trace(mm(H,delta)))
    S = float(np.trace(mm(H,X)))
    gap = float(np.trace(mm(H,delta,delta)))
    tails = [float(sum(w*scalar_tail(float(z),r) for w,z in zip(diagonal_weight,x)))
             for r in range(1,rmax+1)] if max(x,default=0)<0.995 else []
    return dict(T=direct, formula=formula, S=S, gap=gap, X=X, C=C,
                x=x, tails=tails, aligned=aligned)


def algebra_checks(rng):
    emit("PROVED-IDENTITY CHECKS: rational coefficients, scalar and matrix bounds")
    check([coefficient(r) for r in range(1,6)] ==
          [Fq(1),Fq(1,4),Fq(1,8),Fq(5,64),Fq(7,128)],"Catalan coefficients")
    with localcontext() as ctx:
        ctx.prec = 100
        for text in ["0","0.000001","0.001","0.1","0.5","0.9","0.999999"]:
            x = Decimal(text)
            target = 2*x/(1+(1-x).sqrt())
            partial = Decimal(0)
            for r in range(1,13):
                c = coefficient(r)
                partial += Decimal(c.numerator)/Decimal(c.denominator)*x**r
                nxt = coefficient(r+1)
                lower = Decimal(nxt.numerator)/Decimal(nxt.denominator)*x**(r+1)
                remainder = target-partial
                check(remainder+Decimal("1e-95") >= lower,"scalar lower tail")
                check(remainder <= lower/(1-x)+Decimal("1e-95"),"scalar upper tail")
    for K in [1,2,3]:
        for _ in range(40):
            n = 2*K+3
            frame = np.linalg.qr(rng.normal(size=(n,K)))[0]
            empirical = np.linalg.qr(rng.normal(size=(n,K)))[0]
            Q = np.linalg.qr(rng.normal(size=(K,K)))[0]
            weight = mm(Q,np.diag(np.linspace(-2,3,K) if K>1 else [2]),Q.T)
            g = geometry(frame,empirical,weight)
            check(np.isclose(g['T'],g['formula'],rtol=2e-12,atol=2e-12),"Procrustes formula")
            check(np.isclose(g['T']-g['S'],g['gap'],rtol=2e-11,atol=2e-12),"exact gap")
            check(np.min(np.linalg.eigvalsh(g['C']))>=-1e-12,"polar alignment PSD")
            q = float(np.max(g['x']))
            if g['tails']:
                for r,tail in enumerate(g['tails'],1):
                    lower = float(coefficient(r+1))*np.trace(mm(weight,weight,np.linalg.matrix_power(g['X'],r+1)))
                    check(tail>=lower*(1-2e-12),"matrix lower tail")
                    check(tail<=lower/(1-q)*(1+2e-12),"matrix upper tail")
    # Exact constants, independently simplified with rational 2-by-2 inversion.
    a,b,c = Fq(4,5),Fq(1,5),Fq(3,5)
    det = a*c-b*b
    rational_C = ((c*c+b*b)*((a+b)/2)**2 +
                  (a*a+b*b)*((b+c)/2)**2)/det**2
    check(rational_C==Fq(261,242),"asymmetric-block correction constant")
    for B,expected in [(np.array([[1.]]),.25),
                       (np.array([[0.,1.],[1.,0.]]),.5),
                       (np.array([[.8,.2],[.2,.8]]),17/18),
                       (np.array([[.8,.2],[.2,.6]]),261/242)]:
        _,_,_,C,_=block_parameters([20]*len(B),B)
        check(abs(C-expected)<2e-14,"explicit example constant")
    emit("  Algebra and exact example constants passed.")


def exhaustive_checks():
    emit("EXHAUSTIVE CHECKS: all graphs in five rational small-n cases")
    cases = [( [1], [[Fq(1)]], Fq(1,3)),
             ( [2], [[Fq(1)]], Fq(1,3)),
             ( [3], [[Fq(1)]], Fq(2,5)),
             ( [2,2], [[Fq(4,5),Fq(1,5)],[Fq(1,5),Fq(3,5)]], Fq(1,2)),
             ( [2,2], [[Fq(0),Fq(1)],[Fq(1),Fq(0)]], Fq(1,3))]
    for sizes,B,rho in cases:
        n = sum(sizes)
        K = len(sizes)
        labels,frame = population_frame(sizes)
        probs = [[rho*B[int(labels[i])][int(labels[j])] for j in range(n)] for i in range(n)]
        edges = [(i,j) for i in range(n) for j in range(i,n) if probs[i][j]>0]
        moments = [Fq(0),Fq(0),Fq(0)]
        rawmean = [[Fq(0) for _ in range(K)] for _ in range(K)]
        rawsecond = [[Fq(0) for _ in range(K)] for _ in range(K)]
        M,_,_,_,_ = block_parameters(sizes,np.array(B,dtype=float))
        for bits in itertools.product([0,1],repeat=len(edges)):
            probability = Fq(1)
            A = [[0 for _ in range(n)] for _ in range(n)]
            for (i,j),bit in zip(edges,bits):
                A[i][j]=A[j][i]=bit
                probability *= probs[i][j] if bit else 1-probs[i][j]
            sums = [[sum((Fq(A[i][j])-probs[i][j] for j in range(n) if labels[j]==b),Fq(0))
                     for b in range(K)] for i in range(n)]
            quad = sum((sums[i][b]**2/Fq(sizes[b]) for i in range(n) for b in range(K)),Fq(0))
            moments[0] += probability
            moments[1] += probability*quad
            moments[2] += probability*quad**2
            for b in range(K):
                for c in range(K):
                    raw = sum(sums[i][b]*sums[i][c] for i in range(n))
                    rawmean[b][c] += probability*raw
                    rawsecond[b][c] += probability*raw**2
            # Formula holds even when zero graphs cause nonunique eigenvectors.
            vals,vecs = np.linalg.eigh(np.array(A,dtype=float))
            order = np.argsort(np.abs(vals),kind='stable')[-K:]
            g = geometry(frame,vecs[:,order],float(n*rho)*M,0)
            check(abs(g['T']-g['formula'])<2e-12,"small graph Procrustes identity")
            check(abs(g['T']-g['S']-g['gap'])<2e-12,"small graph gap identity")
        mu,var,_,_ = exact_moments(sizes,B,rho)
        check(moments[0]==1,"graph probabilities sum exactly to one")
        check(moments[1]==mu,"exhaustive exact mean")
        check(moments[2]-moments[1]**2==var,"exhaustive exact variance")
        alpha = Fq(min(sizes),n)
        L = max(max(row) for row in B)
        bound = (2*L**2*n*rho**2+4*L*rho)/alpha**2
        for b in range(K):
            for c in range(K):
                exactvar = (rawsecond[b][c]-rawmean[b][c]**2)/(sizes[b]*sizes[c])
                check(exactvar<=bound,"entrywise moment bound")
        emit("  n=%d K=%d graphs=%d exact mean=%s exact variance=%s" %
             (n,K,2**len(edges),mu,var))


def minimum_constant_checks(rng):
    emit('SHARP MINIMUM CHECKS: C >= K/4, equality class and unbalanced pairs')
    def rational_inverse(B):
        K=len(B)
        aug=[[Fq(B[i][j]) for j in range(K)]+
             [Fq(int(i==j)) for j in range(K)] for i in range(K)]
        for j in range(K):
            pivot=next((i for i in range(j,K) if aug[i][j]),None)
            if pivot is None:
                return None
            aug[j],aug[pivot]=aug[pivot],aug[j]
            value=aug[j][j]
            aug[j]=[x/value for x in aug[j]]
            for i in range(K):
                if i!=j:
                    value=aug[i][j]
                    aug[i]=[x-value*y for x,y in zip(aug[i],aug[j])]
        return [row[K:] for row in aug]
    exact_cases=0
    for K,grid,proportions in [
        (2,[Fq(0),Fq(1,2),Fq(1)],[[Fq(1,2),Fq(1,2)],
                                          [Fq(1,3),Fq(2,3)],[Fq(2,3),Fq(1,3)]]),
        (3,[Fq(0),Fq(1)],[[Fq(1,3)]*3,[Fq(1,5),Fq(3,10),Fq(1,2)]])]:
        indices=[(a,b) for a in range(K) for b in range(a,K)]
        for values in itertools.product(grid,repeat=len(indices)):
            B=[[Fq(0) for _ in range(K)] for _ in range(K)]
            for (a,b),value in zip(indices,values):
                B[a][b]=B[b][a]=value
            inv=rational_inverse(B)
            if inv is None:
                continue
            for pi in proportions:
                r=[sum(B[a][b]*pi[b] for b in range(K)) for a in range(K)]
                C=sum(inv[a][b]**2*r[b]**2/(pi[a]*pi[b])
                      for a in range(K) for b in range(K))/4
                expected_equality=(all(sum(x>0 for x in row)==1 for row in B)
                    and all(pi[a]==pi[b] for a in range(K) for b in range(a+1,K) if B[a][b]>0))
                check(C>=Fq(K,4),'rational-grid universal minimum')
                check((C==Fq(K,4))==expected_equality,'rational-grid equality characterization')
                exact_cases+=1
    emit('  %d exhaustive rational block/proportion cases passed.'%exact_cases)
    for K in range(1,6):
        for _ in range(50):
            B=rng.uniform(.05,1.,size=(K,K))
            B=(B+B.T)/2
            if min(abs(np.linalg.eigvalsh(B)))<.02:
                continue
            sizes=rng.integers(8,40,size=K).tolist()
            M,R,G,C,_=block_parameters(sizes,B)
            A0=mm(np.linalg.inv(M),R)
            H=mm(np.diag(1/np.sqrt(np.diag(R))),M,np.diag(1/np.sqrt(np.diag(R))))
            check(np.max(abs(np.linalg.eigvalsh(H)))<=1+2e-12,'normalized block eigenvalue bound')
            check(C>=K/4-2e-11,'universal correction minimum')
            check(abs(4*C-np.sum(A0**2))<1e-8,'constant as squared Frobenius norm')
            if K>1:
                check(C>K/4+1e-8,'strictly positive B has strict inequality')
        # A mixture of singleton and balanced transposition blocks.
        B=np.diag(np.arange(1,K+1,dtype=float))
        sizes=[10]*K
        for a in range(0,K-1,2):
            B[a,a]=B[a+1,a+1]=0
            B[a,a+1]=B[a+1,a]=a+1.5
        _,_,_,C,_=block_parameters(sizes,B)
        check(abs(C-K/4)<2e-12,'all singleton/balanced-pair equality examples')
    _,_,_,C,_=block_parameters([10,20],np.array([[0.,1.],[1.,0.]]))
    check(abs(C-5/8)<2e-14,'unbalanced bipartite constant 5/8')
    emit('  Random invertible nonnegative blocks K=1,...,5 and equality examples passed.')


def perturbation_checks(rng):
    emit("DETERMINISTIC PERTURBATION CHECKS: Riccati identity and remainder bound")
    for _ in range(80):
        n,K = 9,3
        frame = np.linalg.qr(rng.normal(size=(n,K)))[0]
        M = np.diag([4.,-3.,2.] if _%2 else [4.,4.,-2.])
        noise = rng.normal(size=(n,n))
        noise = (noise+noise.T)/2
        noise *= .2/np.linalg.norm(noise,2)
        P = mm(frame,M,frame.T)
        vals,V = np.linalg.eigh(P+noise)
        empirical = V[:,np.argsort(np.abs(vals))[-K:]]
        Y = mm(empirical-mm(frame,frame.T,empirical),np.linalg.inv(mm(frame.T,empirical)))
        QEF = mm(noise,frame)-mm(frame,frame.T,noise,frame)
        rhs = QEF + mm(noise,Y)-mm(frame,frame.T,noise,Y)-mm(Y,frame.T,noise,frame)-mm(Y,frame.T,noise,Y)
        check(np.linalg.norm(mm(Y,M)-rhs)<2e-12,"Riccati identity")
        Y0 = mm(QEF,np.linalg.inv(M))
        y = np.linalg.norm(Y,'fro')
        bound = np.linalg.norm(noise,2)/2*(2*y+y*y)
        check(np.linalg.norm(Y-Y0,'fro')<=bound+2e-12,"Riccati remainder bound")
    emit("  80 positive/negative/repeated-subspace perturbations passed.")


def sample_graph(rng,labels,B,rho):
    n = len(labels)
    rows,cols = [],[]
    for i in range(n):
        js = np.flatnonzero(rng.random(n-i)<rho*B[labels[i],labels[i:]])+i
        rows.extend([i]*len(js))
        cols.extend(js.tolist())
    upper = sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n))
    return upper+upper.T-sparse.diags(upper.diagonal())


def monte_carlo(rng,max_n,reps):
    emit("MEASURED ONLY: sparse graph eigenvectors; no asymptotic claim is tested as a finite theorem")
    models = [('ER',np.array([[1.]])),
              ('bipartite',np.array([[0.,1.],[1.,0.]])),
              ('general B',np.array([[.8,.2],[.2,.6]]))]
    records = []
    sizes_n = [n for n in [256,512,1024,2048,4096] if n<=max_n]
    for name,B in models:
        for n in sizes_n:
            K = len(B)
            sizes = [n//K]*K
            labels,frame = population_frame(sizes)
            M,R,G,C,kappa = block_parameters(sizes,B)
            d = 8*math.log(n)
            rho = d/n
            mu,var,wvar,lvar = map(float,exact_moments(sizes,B.tolist(),rho))
            values,ratios,scaledtails,standardized,lln = [],[],[],[],[]
            for _ in range(reps):
                A = sample_graph(rng,labels,B,rho)
                _,vectors = eigsh(A,k=K,which='LM',tol=1e-10,
                                   v0=rng.normal(size=n),maxiter=5000)
                g = geometry(frame,vectors,d*M)
                check(abs(g['T']-g['formula'])<1e-7,"Monte Carlo ambient/angle identity")
                check(abs(g['gap']-(g['T']-g['S']))<1e-7,"Monte Carlo gap identity")
                EF = A@frame-mm(frame,d*M)
                quad = float(np.sum(EF**2))
                standardized.append((quad-mu)/math.sqrt(var))
                values.append(g['gap'])
                ratios.append(g['gap']/(d/math.sqrt(n)))
                scaledtails.append([d**(r-1)*g['tails'][r-1] for r in [1,2,3]])
                lln.append(np.linalg.norm(d*g['X']-G,'fro')/np.linalg.norm(G,'fro'))
            row = dict(model=name,n=n,reps=reps,d=d,rho=rho,C=C,kappa=kappa,
                       correction_mean=float(np.mean(values)),correction_sd=float(np.std(values,ddof=1)),
                       correction_se=float(np.std(values,ddof=1)/math.sqrt(reps)),
                       correction_over_scale=float(np.mean(ratios)),
                       scaled_tail_means=np.mean(scaledtails,axis=0).tolist(),
                       tail_limits=[float(coefficient(r+1))*float(np.trace(mm(M,M,np.linalg.matrix_power(G,r+1)))) for r in [1,2,3]],
                       relative_matrix_lln_error=float(np.mean(lln)),
                       quadratic_z_mean=float(np.mean(standardized)),quadratic_z_sd=float(np.std(standardized,ddof=1)),
                       variance_over_kappa_scale=var/(kappa*d*d/n),
                       standardized_quadratic=standardized)
            records.append(row)
            emit("  %-10s n=%4d gap=%.6f +/- %.6f(SE), limit=%.6f; gap/(d/sqrt(n))=%.4f; Q z mean=%.3f sd=%.3f" %
                 (name,n,row['correction_mean'],row['correction_se'],C,
                  row['correction_over_scale'],row['quadratic_z_mean'],row['quadratic_z_sd']))
    return records


def threshold_checks_and_figure(records):
    emit("EXACT SYNTHETIC ANGLES: truncation depth at d=log(n), x=1/d (not random graphs)")
    table = []
    for t in [10.,50.,100.,500.,1000.,10000.]:
        d = t
        threshold = t/(2*math.log(t))
        row = dict(log_n=t,d=d,first_order_depth=threshold)
        for tag,r in [('below',max(1,int(.8*threshold))),('above',int(math.ceil(1.2*threshold)))]:
            # Sum tail/coefficient/x**(r+1); values near one, so no underflow.
            term,total = 1.,1.
            m = r+1
            for _ in range(100):
                term *= (2*m-1)/(2*m+2)/d
                total += term
                m += 1
                if term<1e-17: break
            logc = math.lgamma(2*r+1)-2*math.lgamma(r+1)-math.log(r+1)-r*math.log(4)
            logratio = .5*t-r*math.log(d)+logc+math.log(total)
            row[tag+'_r']=r
            row[tag+'_log_remainder_over_scale']=logratio
        table.append(row)
        emit("  log(n)=%g r-= %d log(R-/s)=%.3f; r+=%d log(R+/s)=%.3f" %
             (t,row['below_r'],row['below_log_remainder_over_scale'],row['above_r'],row['above_log_remainder_over_scale']))
    check(table[-1]['below_log_remainder_over_scale']>100,"below-threshold synthetic example")
    check(table[-1]['above_log_remainder_over_scale']<-100,"above-threshold synthetic example")
    fig,axes = plt.subplots(1,2,figsize=(11,4.1),constrained_layout=True)
    for name in sorted({r['model'] for r in records}):
        rows = [r for r in records if r['model']==name]
        axes[0].errorbar([r['n'] for r in rows],[r['correction_mean']/r['C'] for r in rows],
                         yerr=[2*r['correction_se']/r['C'] for r in rows],marker='o',capsize=3,label=name)
    axes[0].axhline(1,color='black',ls='--',lw=1,label='proved asymptotic ratio')
    axes[0].set_xscale('log',base=2)
    axes[0].set_xlabel('vertices n; d = 8 log(n)')
    axes[0].set_ylabel('measured (T - S) / C(B, pi)')
    axes[0].set_title('(a) Graph simulations: means +/- 2 SE')
    axes[0].legend(fontsize=8)
    ts=np.linspace(8,250,240)
    for r in [1,2,3]:
        ys=[]
        for t in ts:
            logratio=.5*t-r*math.log(t)+math.log(float(coefficient(r+1)))
            # Tail ratio between 1 and 1/(1-1/t); plot its exact positive sum.
            term,total=1.,1.
            m=r+1
            for _ in range(100):
                term *= (2*m-1)/(2*m+2)/t
                total += term
                m += 1
                if term<1e-17: break
            ys.append((logratio+math.log(total))/math.log(10))
        axes[1].plot(ts/math.log(10),ys,label='fixed r = %d'%r)
    ys=[]
    for t in ts:
        r=math.ceil(1.2*t/(2*math.log(t)))
        logc=math.lgamma(2*r+1)-2*math.lgamma(r+1)-math.log(r+1)-r*math.log(4)
        ys.append((.5*t-r*math.log(t)+logc)/math.log(10))
    axes[1].plot(ts/math.log(10),ys,label='r = ceil(1.2 r*)',color='black')
    axes[1].axhline(0,color='gray',ls='--',lw=1)
    axes[1].set_xlabel('log10(n); exact angles x = 1/log(n)')
    axes[1].set_ylabel('log10[(T - T_r) / (d/sqrt(n))]')
    axes[1].set_title('(b) Synthetic angles: fixed truncations fail')
    axes[1].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.2)
    for suffix in ['pdf','png']:
        fig.savefig(ROOT/'figures'/('barrier.'+suffix),dpi=170)
    plt.close(fig)
    # A separate diagnostic, expressly not a finite-sample normality certificate.
    fig,ax=plt.subplots(figsize=(5,4),constrained_layout=True)
    for name in sorted({r['model'] for r in records}):
        row=max([r for r in records if r['model']==name],key=lambda r:r['n'])
        zs=np.sort(row['standardized_quadratic'])
        qs=norm.ppf((np.arange(len(zs))+.5)/len(zs))
        ax.plot(qs,zs,'o',ms=3,label=name)
    ax.plot([-3,3],[-3,3],color='black',lw=1)
    ax.set(xlabel='standard Gaussian quantile',ylabel='standardized quadratic surrogate',
           title='Monte Carlo diagnostic; not the target-loss CLT')
    ax.legend(fontsize=8)
    fig.savefig(ROOT/'figures'/'quadratic_qq.pdf')
    plt.close(fig)
    return table


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-n',type=int,default=2048)
    parser.add_argument('--reps',type=int,default=64)
    parser.add_argument('--seed',type=int,default=2120411)
    args=parser.parse_args()
    if args.max_n<256 or args.max_n>4096 or args.reps<2 or args.reps>512:
        parser.error('require 256 <= max-n <= 4096 and 2 <= reps <= 512')
    started=time.perf_counter()
    rss_stop = threading.Event()
    rss_peak = [0]
    if psutil is not None:
        process = psutil.Process()
        def sample_rss():
            while not rss_stop.is_set():
                rss_peak[0] = max(rss_peak[0], process.memory_info().rss)
                rss_stop.wait(0.025)
        rss_thread = threading.Thread(target=sample_rss,daemon=True)
        rss_thread.start()
    (ROOT/'figures').mkdir(exist_ok=True)
    emit('standalone research / Sparse stochastic-block-model Procrustes truncation verification, seed=%d'%args.seed)
    emit('Python %s; %s %s; NumPy %s; SciPy %s; Matplotlib %s' %
         (sys.version.split()[0],platform.system(),platform.machine(),np.__version__,scipy.__version__,matplotlib.__version__))
    emit('OMP_NUM_THREADS=%s; all configured BLAS thread variables forced to 1 before imports'%os.environ['OMP_NUM_THREADS'])
    emit('No claim of actual execution on Windows/Linux: this run records its host above.')
    emit('Memory design: sparse graphs, O(n+edges) sampler; n<=4096, K<=2 in graph simulations, K<=5 in finite checks; no n^3 tensors.')
    np.seterr(over='raise',invalid='raise',divide='raise')
    rng=np.random.default_rng(args.seed)
    algebra_checks(rng)
    exhaustive_checks()
    minimum_constant_checks(np.random.default_rng(args.seed+1))
    perturbation_checks(rng)
    records=monte_carlo(rng,args.max_n,args.reps)
    table=threshold_checks_and_figure(records)
    # Formal empty-graph counterexample: union bound at rho=n^-3, loops allowed.
    for n in [2,10,100,1000]:
        expected=Fq(n*(n+1),2*n**3)
        check(expected<=Fq(1,n),"empty-graph union bound")
    emit('Formal missing-lower-bound example: rho=n^-3 gives P(A!=0)<= (n+1)/(2n^2)<=1/n.')
    if psutil is not None:
        rss_stop.set()
        rss_thread.join(timeout=1)
        check(rss_peak[0] < 1_500_000_000,'sampled RSS below 1.5 GB')
        emit('Sampled peak process RSS: %.3f MB (portable optional psutil, 25 ms sampling).'%(rss_peak[0]/1_000_000))
    else:
        emit('Peak RSS not measured: optional psutil unavailable; bounded sparse allocation design applies.')
    emit('RESULT: PASS; %d finite assertions, exhaustive rational checks and numerical identities.'%CHECKS)
    emit('MEASURED outputs are descriptive; Monte Carlo deviations never establish or refute an asymptotic theorem.')
    emit('LIMITATION: no explicit sparse centering or Gaussian limit for T has been proved by this script.')
    elapsed=time.perf_counter()-started
    emit('Elapsed seconds: %.3f'%elapsed)
    data=dict(seed=args.seed,max_n=args.max_n,reps=args.reps,assertions=CHECKS,
              platform=platform.system(),elapsed_seconds=elapsed,
              sampled_peak_rss_bytes=rss_peak[0] or None,records=records,synthetic_angles=table)
    (ROOT/'verification_data.json').write_bytes((json.dumps(data,indent=2,allow_nan=False)+'\n').replace('\r\n','\n').encode('utf-8'))
    (ROOT/'VERIFICATION.txt').write_bytes(('\n'.join(LOG)+'\n').replace('\r\n','\n').encode('utf-8'))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        emit('RESULT: FAIL: %s: %s'%(type(exc).__name__,exc))
        (ROOT/'VERIFICATION.txt').write_bytes(('\n'.join(LOG)+'\n').replace('\r\n','\n').encode('utf-8'))
        raise
