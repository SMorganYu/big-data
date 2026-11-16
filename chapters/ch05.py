"""Chapter 5: multivariate regression forecasts and singular projections."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from common import series,save

def forecast(Y, horizon, origin=700, projection=None):
    """Fit pairs Y[t] -> Y[t+horizon] using only t+horizon < origin."""
    n=200
    # 200 historical pairs with labels observed strictly before the forecast origin.
    times=np.arange(origin-horizon-n,origin-horizon)
    assert times.min()>=0 and times.max()+horizon<origin
    X=Y[times]; targets=Y[times+horizon]
    current=Y[origin-1]
    if projection is not None:
        k = int(projection)
        if not 1 <= k <= X.shape[1]:
            raise ValueError(f"projection must be in [1, {X.shape[1]}], got {projection!r}")
        mu = X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        W = Vt[:k].T  # shape (5, k), columns are principal directions
        features = (X - mu) @ W
        future = (targets - mu) @ W
        now = (current - mu) @ W
        xm = features.mean(axis=0)
        ym = future.mean(axis=0)
        cov = np.cov(np.column_stack((features, future)), rowvar=False)
        coeff = np.linalg.pinv(cov[:k, :k]) @ cov[:k, k:]
        prediction_reduced = ym + (now - xm) @ coeff  # shape (k,)
        # Inverse transform: (k,) @ (k, 5) -> (5,), then add mean.
        return mu + prediction_reduced @ W.T
    xm=X.mean(axis=0);ym=targets[-20:].mean(axis=0)
    # Use a 5+5 covariance block for all output components.
    covariance=np.cov(np.column_stack((X,targets)),rowvar=False)
    coefficient=np.linalg.pinv(covariance[:5,:5])@covariance[:5,5:]
    return ym+(current-xm)@coefficient

def run():
    Y=series()
    origin=700
    horizons=[1,3,5,10,20]
    metrics={}
    for r in horizons:
        predictions=[];real=[]
        for t in range(origin,origin+60):
            predictions.append(forecast(Y,r,t))
            real.append(Y[t+r-1])
        predictions=np.array(predictions);real=np.array(real)
        metrics[str(r)]=float(mean_squared_error(real,predictions))
        plt.plot(real[:,0],alpha=.7,label=f"actual r={r}" if r==1 else None)
        plt.plot(predictions[:,0],alpha=.7,label=f"forecast r={r}")
    plt.legend(fontsize=8);plt.xlabel("forecast origin");plt.ylabel("component 1")
    save("ch05_5_1_5_2",{"mse_by_horizon":metrics})
    r=5;pred=np.array([forecast(Y,r,t) for t in range(origin,origin+100)])
    actual=Y[np.arange(origin,origin+100)+r-1]
    fig,axes=plt.subplots(5,1,figsize=(10,9),sharex=True)
    for j,ax in enumerate(axes):
        ax.plot(actual[:,j],label="actual");ax.plot(pred[:,j],label="forecast")
        ax.set_ylabel(f"Y{j+1}")
    axes[0].legend();save("ch05_5_3",{"mse_by_component":np.mean((pred-actual)**2,axis=0).tolist()})
    # 90% of centered covariance information is captured by squared singular values.
    X=Y[origin-205:origin-5];mu=X.mean(axis=0)
    _,s,Vt=np.linalg.svd(X-mu,full_matrices=False)
    cumulative=np.cumsum(s*s)/np.sum(s*s)
    k=int(np.searchsorted(cumulative,.90)+1)
    assert cumulative[k-1]>=.90
    plt.plot(range(1,6),cumulative,"o-");plt.axhline(.90,linestyle="--")
    save("ch05_5_4",{"components_k":k,"explained_cumulative":cumulative.tolist()})
    projected=np.array([forecast(Y,r,t,projection=k) for t in range(origin,origin+100)])
    plt.plot(actual[:,0],label="actual");plt.plot(pred[:,0],label="original");plt.plot(projected[:,0],label=f"SVD k={k}");plt.legend()
    save("ch05_5_5",{"k":k,"original_mse":float(mean_squared_error(actual,pred)),"projection_mse":float(mean_squared_error(actual,projected))})
    return {"5.1-5.2":metrics,"5.3":"5 channels","5.4":k,"5.5":"SVD inverse transform"}
