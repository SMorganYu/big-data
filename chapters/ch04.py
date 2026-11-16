"""Chapter 4: k-means, hierarchical clusters, 10-component correlation/sign analysis."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_rand_score
from scipy.cluster.hierarchy import linkage,fcluster,dendrogram
from scipy.spatial import ConvexHull
from scipy.spatial.distance import squareform
from common import series,save

def sign_agreement(X):
    """Lukashin-style agreement: +1 equal movement directions, -1 opposite."""
    signs=np.sign(np.diff(X,axis=0))
    n=signs.shape[1];R=np.eye(n)
    for i in range(n):
        for j in range(i):
            mask=(signs[:,i]!=0)&(signs[:,j]!=0)
            r=np.mean(signs[mask,i]*signs[mask,j]) if mask.any() else 0
            R[i,j]=R[j,i]=r
    return R

def cluster_columns(C, groups=3):
    """Cluster variables by absolute correlation/sign agreement.

    Floating point correlations can differ in mirrored cells by ~1e-16;
    scipy.spatial.distance.squareform requires an exactly symmetric matrix.
    """
    C = np.asarray(C, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("Expected a square component similarity matrix")
    C = np.clip(np.nan_to_num((C + C.T) / 2), -1.0, 1.0)
    D = np.maximum(0.0, 1.0 - np.abs(C))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    tree = linkage(squareform(D, checks=True), method="average")
    return fcluster(tree, groups, criterion="maxclust"), tree

def run():
    rng=np.random.default_rng(404)
    cov=[[[1,.4],[.4,.8]],[[1.5,-.3],[-.3,.9]],[[.7,.1],[.1,1.2]]]
    means=[[-4,-1],[0,4],[4,-1]]
    pieces=[rng.multivariate_normal(means[i],cov[i],120) for i in range(3)]
    X=np.vstack(pieces); labels=np.repeat(np.arange(3),120)
    km=KMeans(n_clusters=3,n_init=15,random_state=4).fit(X)
    hierarchy=linkage(X,method="ward")
    hc=fcluster(hierarchy,3,criterion="maxclust")
    for i in range(3):
        points=X[km.labels_==i]
        plt.scatter(*points.T,s=9)
        if len(points)>2:
            h=ConvexHull(points);plt.plot(*points[np.r_[h.vertices,h.vertices[0]]].T)
    result={"silhouette_kmeans":silhouette_score(X,km.labels_),"silhouette_hierarchy":silhouette_score(X,hc),"ari_kmeans":adjusted_rand_score(labels,km.labels_)}
    save("ch04_4_1_4_3",result)
    plt.figure(figsize=(9,3));dendrogram(hierarchy,truncate_mode="lastp",p=15)
    save("ch04_hierarchy")
    Y=series(); components=np.column_stack([Y[:500],Y[500:1000]])
    corr=np.corrcoef(components,rowvar=False)
    signed=sign_agreement(components)
    c1,t1=cluster_columns(corr);c2,t2=cluster_columns(signed)
    plt.imshow(np.abs(corr),vmin=0,vmax=1);plt.colorbar();save("ch04_10_components_correlation")
    plt.imshow(signed,vmin=-1,vmax=1,cmap="coolwarm");plt.colorbar()
    summary={"correlation_clusters":c1.tolist(),"sign_clusters":c2.tolist(),"sign_matrix":signed.tolist(),"correlation_matrix":corr.tolist()}
    save("ch04_10_components_sign",summary)
    return {"4.1-4.3":result,"1-2":summary}
