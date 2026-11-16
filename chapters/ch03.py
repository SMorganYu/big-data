"""Chapter 3: SVD, iterative SVD, LR-distance, pseudoinverse."""
import numpy as np
import matplotlib.pyplot as plt
from common import series,save

def power_svd(A, tol=1e-10, max_iter=3000):
    """Sequential dominant singular-triplet extraction with rank-one deflation."""
    residual=A.copy().astype(float); us=[]; vs=[]; ss=[]
    for j in range(min(A.shape)):
        v=np.ones(A.shape[1]);v[j%len(v)]+=1;v/=np.linalg.norm(v)
        last=0.
        for _ in range(max_iter):
            u=residual@v;un=np.linalg.norm(u)
            if un<tol:break
            u/=un
            v=residual.T@u;vn=np.linalg.norm(v)
            if vn<tol:break
            v/=vn
            s=float(u@residual@v)
            if abs(s-last)<tol*max(1,s):break
            last=s
        if un<tol or vn<tol:break
        us.append(u);vs.append(v);ss.append(s)
        residual-=s*np.outer(u,v)
    return np.array(us).T,np.array(ss),np.array(vs).T

def lr_distance(z, A, k):
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    coords=(z@vt[:k].T)/np.maximum(s[:k],1e-12)
    return float(np.min(np.linalg.norm(u[:,:k]-coords,axis=1)))

def manual_pinv(A):
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    cut=np.finfo(float).eps*max(A.shape)*s[0]
    return (vt.T*np.where(s>cut,1/np.maximum(s,cut),0))@u.T

def run():
    Y=series()
    # Full SVD of 1000x5 yields U 1000x1000, singular diagonal 1000x5, V 5x5.
    U,s,Vt=np.linalg.svd(Y,full_matrices=True)
    full_S=np.zeros(Y.shape);np.fill_diagonal(full_S,s)
    error_full=float(np.linalg.norm(Y-U@full_S@Vt))
    u,s2,vt=np.linalg.svd(Y,full_matrices=False)
    error_econ=float(np.linalg.norm(Y-u@np.diag(s2)@vt))
    assert U.shape==(1000,1000) and u.shape==(1000,5) and error_econ<1e-6
    pu,ps,pv=power_svd(Y)
    singular_close=bool(np.allclose(ps,s2,rtol=.005,atol=.005))
    plt.plot(s2,"o-",label="NumPy SVD");plt.plot(ps,"x--",label="Power iterations");plt.legend()
    save("ch03_1",{"full_shapes":[list(U.shape),list(full_S.shape),list(Vt.shape)],"economy_shapes":[list(u.shape),[5,5],list(vt.shape)],"reconstruction_errors":[error_full,error_econ],"singular_values_allclose":singular_close})
    Y1,Y2=Y[:200],Y[-200:]
    metrics={}
    for k in [1,2,3]:
        for idx in [250,300,500,700]:
            d1=lr_distance(Y[idx],Y1,k);d2=lr_distance(Y[idx],Y2,k)
            metrics[f"k{k}_index{idx}"]={"d1":d1,"d2":d2,"class":1 if d1<=d2 else 2}
    plt.plot([1,2,3],[metrics[f"k{k}_index300"]["d1"] for k in [1,2,3]],"o-",label="Y1")
    plt.plot([1,2,3],[metrics[f"k{k}_index300"]["d2"] for k in [1,2,3]],"o-",label="Y2")
    plt.legend();save("ch03_2",metrics)
    A=Y[:20];P=np.linalg.pinv(A);Pm=manual_pinv(A)
    residuals=[np.linalg.norm(A@P@A-A),np.linalg.norm(P@A@P-P),np.linalg.norm((A@P).T-A@P),np.linalg.norm((P@A).T-P@A)]
    assert max(residuals)<1e-6 and np.allclose(P,Pm)
    B=np.array([[1,1],[2,-1],[-1,2]],float);b=np.array([2,0,1.1])
    sol=np.linalg.pinv(B)@b
    x=np.linspace(-1,3,150)
    for i in range(3):
        plt.plot(x,(b[i]-B[i,0]*x)/B[i,1],label="Equation "+str(i+1))
    plt.scatter(*sol,c="black",marker="x",s=120,label="Least squares");plt.ylim(-3,5);plt.legend()
    save("ch03_3",{"moore_penrose_residuals":residuals,"manual_pinv_equal":True,"least_squares":sol.tolist()})
    return {"1.1":error_full,"1.2":singular_close,"2.1-2.3":metrics,"3.1-3.2":residuals}
