"""Chapter 7: SVM maximum-margin separating line from convex hull vertices only."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from sklearn.svm import SVC
from common import save

def run():
    rng=np.random.default_rng(707)
    centers=[(1,3.5),(-1,-3.5)]
    cov=np.array([[.65,.1],[.1,.75]])
    clouds=[rng.multivariate_normal(c,cov,size=100) for c in centers]
    hulls=[ConvexHull(c) for c in clouds]
    hull_points=np.vstack([clouds[i][h.vertices] for i,h in enumerate(hulls)])
    labels=np.r_[np.ones(len(hulls[0].vertices)),np.zeros(len(hulls[1].vertices))]
    model=SVC(kernel="linear",C=1e6).fit(hull_points,labels)
    w=model.coef_[0];b=model.intercept_[0];width=2/np.linalg.norm(w)
    assert np.all(model.predict(hull_points)==labels)
    xs=np.linspace(-3.5,4.,200)
    for c,h in zip(clouds,hulls):
        plt.scatter(*c.T,s=10)
        v=np.r_[h.vertices,h.vertices[0]];plt.plot(*c[v].T)
    for level,sty in [(0,"-"),(-1,"--"),(1,"--")]:
        plt.plot(xs,(level-b-w[0]*xs)/w[1],linestyle=sty,c="black")
    plt.scatter(*model.support_vectors_.T,s=80,facecolors="none",edgecolors="red")
    plt.title(f"Hard margin = {width:.3f}")
    save("ch07_1_3",{"hull_vertex_counts":[len(h.vertices) for h in hulls],"margin_width":float(width),"support_vectors":len(model.support_)})
    return {"7.1":"convex hulls","7.2":float(width),"7.3":"figure"}
