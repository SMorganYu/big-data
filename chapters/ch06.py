"""Chapter 6: coordinate and bearing sensor fusion; MLE and Bayesian slope."""
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from common import save

def wrap(a):return np.arctan2(np.sin(a),np.cos(a))
def run():
    x,y=sp.symbols("x y",real=True)
    bearing=sp.atan(x/y)
    gradient=sp.Matrix([sp.diff(bearing,x),sp.diff(bearing,y)])
    true=np.array([3.,8.]);Sigma=np.array([[.4,.12],[.12,.8]])
    g=np.array(gradient.subs({x:true[0],y:true[1]}),dtype=float).reshape(2)
    variance=float(g@Sigma@g)
    assert variance>0
    rng=np.random.default_rng(606)
    n=12000
    sampled=rng.multivariate_normal(true,Sigma,size=n)
    angles=np.arctan2(sampled[:,0],sampled[:,1])
    original=np.arctan2(true[0],true[1])
    mcvar=float(np.var(wrap(angles-original)))
    plt.hist(wrap(angles-original),bins=65,density=True);save("ch06_1",{"delta_variance":variance,"monte_carlo_variance":mcvar,"gradient":g.tolist()})
    # Combine independent estimates on locally unwrapped angles.
    estimate=true+rng.multivariate_normal([0,0],Sigma)
    p_coord=np.arctan2(estimate[0],estimate[1])
    p_sensor=original+.035
    var_sensor=.025**2
    p_fused=p_coord+(wrap(p_sensor-p_coord))*(variance/(variance+var_sensor))
    fused_var=1/(1/variance+1/var_sensor)
    plt.bar(["coordinates","bearing","fused"],[variance,var_sensor,fused_var])
    save("ch06_2",{"fused_bearing":float(p_fused),"fused_variance":fused_var})
    # Weighted linearized bearing constraint x - tan(p_sensor)*y=0.
    ratio=np.tan(p_sensor)
    A=np.array([[1,0],[0,1],[1,-ratio]],float)
    b=np.array([estimate[0],estimate[1],0.])
    var_ratio=(1+ratio**2)**2*var_sensor
    cov_bearing_constraint=max(1e-10,estimate[1]**2*var_ratio)
    Q=np.diag([1.,1.,cov_bearing_constraint])
    Q[:2,:2]=Sigma
    L=np.linalg.cholesky(np.linalg.inv(Q)).T
    location=np.linalg.lstsq(L@A,L@b,rcond=None)[0]
    plt.scatter(*true,label="true");plt.scatter(*estimate,label="coordinates");plt.scatter(*location,label="fused");plt.legend()
    save("ch06_3",{"coordinate_estimate":estimate.tolist(),"fused_location":location.tolist()})
    xx=np.linspace(.2,4,100);a_true=2.4;sigma=.3
    yy=a_true*xx+rng.normal(0,sigma,len(xx))
    a_mle=float(np.polyfit(xx,yy,1)[0])
    a_no_intercept=float(xx@yy/(xx@xx))  # model y=a*x as specified in textbook
    plt.scatter(xx,yy,s=8);plt.plot(xx,a_no_intercept*xx,label="OLS through origin");plt.legend()
    save("ch06_4",{"a_true":a_true,"np_polyfit_slope":a_mle,"a_hat_origin":a_no_intercept})
    a0=2.0;prior_sigma=.25
    posterior_var=1/((xx@xx)/(sigma*sigma)+1/(prior_sigma**2))
    posterior_mean=posterior_var*((xx@yy)/(sigma*sigma)+a0/(prior_sigma**2))
    plt.bar(["MLE","Bayesian MAP"],[a_no_intercept,posterior_mean]);plt.axhline(a_true,c="black",ls="--")
    save("ch06_5",{"mle":a_no_intercept,"posterior_mean_map":float(posterior_mean),"posterior_variance":float(posterior_var)})
    return {"6.1":variance,"6.2":p_fused,"6.3":location.tolist(),"6.4":a_no_intercept,"6.5":float(posterior_mean)}
