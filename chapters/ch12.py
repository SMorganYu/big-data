"""Chapter 12: cognitive map and scenario impulse modelling."""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from common import save

def map_network():
    factors=["investment","public_transit","road_capacity","congestion","air_quality","mobility","population","fares","safety","economy"]
    roles={"investment":"control","fares":"control","mobility":"target","air_quality":"target","congestion":"indicator","safety":"target"}
    links=[("investment","public_transit",.8),("investment","road_capacity",.5),("public_transit","congestion",-.65),("road_capacity","congestion",-.4),("congestion","air_quality",-.7),("congestion","mobility",-.7),("public_transit","mobility",.8),("fares","public_transit",-.4),("population","congestion",.6),("safety","mobility",.5),("economy","investment",.4),("mobility","economy",.3),("road_capacity","safety",.2)]
    G=nx.DiGraph()
    G.add_nodes_from(factors)
    for u,v,w in links:G.add_edge(u,v,weight=w)
    return G,factors,roles

def simulate(W,impulses,steps=10,damping=.45):
    """Linear influence response, damped to keep trajectories bounded."""
    x=np.zeros(W.shape[0]);history=[x.copy()]
    for step in range(steps):
        shock=impulses.get(step,np.zeros(len(x)))
        x=damping*(W.T@x)+shock
        history.append(x.copy())
    return np.array(history)

def run():
    G,names,roles=map_network();W=nx.to_numpy_array(G,nodelist=names,weight="weight")
    pos=nx.spring_layout(G,seed=12)
    colors=[{"control":"#f6cc73","target":"#a8dfc8","indicator":"#a9b6ed"}.get(roles.get(x),"#dddddd") for x in names]
    nx.draw(G,pos,with_labels=True,node_color=colors,node_size=850,font_size=7,arrows=True)
    save("ch12_12_1",{"names":names,"roles":roles,"weights":W.tolist()})
    initial=np.zeros(len(names));initial[names.index("investment")]=1
    path=simulate(W,{0:initial})
    for key in ["mobility","air_quality","safety"]:
        plt.plot(path[:,names.index(key)],label=key)
    plt.legend();save("ch12_12_2",{"response":path.tolist()})
    scenarios={"self_development":0.,"soft_management":.5,"strong_management":1.}
    targets=np.array([.22,.12,.08])
    out={}
    for label,intensity in scenarios.items():
        shock=np.zeros(len(names));shock[names.index("investment")]=intensity
        trajectory=simulate(W,{0:shock,3:shock*.5})
        final=trajectory[-1,[names.index(i) for i in ["mobility","air_quality","safety"]]]
        error=float(np.linalg.norm(final-targets))
        out[label]={"target_values":final.tolist(),"distance_to_target":error}
        plt.plot(trajectory[:,names.index("mobility")],label=label)
    plt.legend();save("ch12_12_3",out)
    return {"12.1":"10-factor map","12.2":"10-step impulse","12.3":out}
