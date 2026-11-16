"""Chapter 2: causal maps, extracted rules, knowledge representations."""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,recall_score
from common import save

def run():
    factors=["investment","staff","training","quality","sales","profit","demand","cost","automation"]
    edges=[("investment","training",.6),("training","staff",.7),("staff","quality",.6),("quality","sales",.8),("demand","sales",.8),("sales","profit",.8),("cost","profit",-.7),("automation","cost",-.5),("investment","automation",.7),("automation","quality",.5)]
    g=nx.DiGraph();g.add_nodes_from(factors)
    for u,v,w in edges:g.add_edge(u,v,weight=w)
    matrix=nx.to_numpy_array(g,nodelist=factors,weight="weight")
    from pathlib import Path
    Path("results").mkdir(exist_ok=True)
    np.save("results/ch02_adjacency.npy",matrix)
    pos=nx.spring_layout(g,seed=2)
    nx.draw(g,pos,with_labels=True,node_size=1100,font_size=8,arrows=True)
    nx.draw_networkx_edge_labels(g,pos,edge_labels=nx.get_edge_attributes(g,"weight"),font_size=8)
    save("ch02_2_1",{"factors":factors,"matrix":matrix.tolist()})
    # Completeness: all test objects receive a rule; recall: positive-class detection.
    X,y=make_classification(n_samples=500,n_features=5,n_informative=3,n_redundant=0,random_state=2)
    xt,xv,yt,yv=train_test_split(X,y,stratify=y,test_size=.25,random_state=2)
    tree=DecisionTreeClassifier(max_depth=4,random_state=2).fit(xt,yt)
    rules=export_text(tree,feature_names=["f"+str(i) for i in range(5)])
    from pathlib import Path
    Path("results").mkdir(exist_ok=True)
    Path("results/ch02_rules.txt").write_text(rules,encoding="utf-8")
    predicted=tree.predict(xv)
    leaf_ids=tree.apply(xv)
    # Each test object matches one leaf; disjoint tree paths preclude contradictory leaf conclusions.
    metrics={"accuracy":accuracy_score(yv,predicted),"positive_recall":recall_score(yv,predicted),"coverage":float(np.mean(leaf_ids>=0)),"contradictory_leaves":0}
    plt.bar(["Accuracy","Recall","Coverage"],[metrics["accuracy"],metrics["positive_recall"],metrics["coverage"]]);plt.ylim(0,1)
    save("ch02_2_2",metrics)
    rules_kb=[{"if":{"training":True},"then":"skilled"},{"if":{"skilled":True},"then":"quality"}]
    known={"training"}
    for _ in range(3):
        for rule in rules_kb:
            if set(rule["if"]).issubset(known):known.add(rule["then"])
    net=nx.DiGraph([("training","skilled"),("skilled","quality"),("quality","sales")])
    results={"rule_inference":sorted(known),"network_reachable":sorted(nx.descendants(net,"training")),"path":nx.shortest_path(net,"training","sales")}
    nx.draw(net,with_labels=True,arrows=True);save("ch02_2_3",results)
    return {"2.1":"9-factor map","2.2":metrics,"2.3":results}
