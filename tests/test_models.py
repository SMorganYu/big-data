"""Fast mathematical smoke tests independent from rendered result files."""
import numpy as np
from common import series
from chapters.ch03 import power_svd,manual_pinv,lr_distance
from chapters.ch04 import sign_agreement,cluster_columns
from chapters.ch05 import forecast
from chapters.ch11 import anfis_design
from chapters.ch12 import map_network,simulate

def test_input_series_reproducible():
    first=series()
    assert first.shape==(1000,5)
    assert np.array_equal(first,series())

def test_svd_power_triplets():
    rng=np.random.default_rng(12)
    A=rng.normal(size=(30,5))
    U,s,V=power_svd(A)
    reference=np.linalg.svd(A,compute_uv=False)
    assert s.shape==(5,)
    assert np.allclose(s,reference,rtol=1e-3,atol=1e-3)
    assert np.allclose(A,U@np.diag(s)@V.T,rtol=1e-3,atol=1e-3)

def test_pseudoinverse_identities():
    A=np.random.default_rng(3).normal(size=(20,5))
    P=manual_pinv(A)
    assert np.allclose(A@P@A,A)
    assert np.allclose(P@A@P,P)
    assert np.allclose((A@P).T,A@P)

def test_lukashin_sign_agreement():
    X=np.column_stack([np.arange(10),np.arange(10),-np.arange(10)])
    R=sign_agreement(X)
    assert np.isclose(R[0,1],1.)
    assert np.isclose(R[0,2],-1.)

def test_forecasts_are_finite():
    Y=series()
    for r in [1,3,10]:
        f=forecast(Y,r,700)
        assert f.shape==(5,) and np.isfinite(f).all()

def test_anfis_features():
    matrix=anfis_design(np.linspace(-1,1,12),np.array([-.5,.5]),.8)
    assert matrix.shape==(12,4)
    assert np.allclose(matrix[:,:2].sum(axis=1),1.)

def test_cognitive_impulse_model():
    G,names,roles=map_network()
    assert len(names)==10 and len(G.nodes)==10
    W=__import__("networkx").to_numpy_array(G,nodelist=names,weight="weight")
    history=simulate(W,{0:np.ones(10)},steps=8)
    assert history.shape==(9,10) and np.isfinite(history).all()

def test_clustering_tolerates_rounding_asymmetry():
    similarities = np.array([[1.0, 0.67, 0.3],
                             [0.67 + 1e-13, 1.0, 0.18],
                             [0.3, 0.18, 1.0]])
    labels, tree = cluster_columns(similarities, groups=2)
    assert len(labels) == 3 and tree.shape == (2, 4)

def test_projection_forecast_recovers_five_features_for_all_k():
    """Regression for 3-d latent vector @ 5x3 basis shape mismatch."""
    Y = series()
    for horizon in (1, 5, 10):
        for k in range(1, 6):
            prediction = forecast(Y, horizon, origin=700, projection=k)
            assert prediction.shape == (5,), (horizon, k, prediction.shape)
            assert np.isfinite(prediction).all()


def test_projection_forecast_rejects_invalid_component_count():
    Y = series()
    import pytest
    for k in (0, 6):
        with pytest.raises(ValueError):
            forecast(Y, 5, origin=700, projection=k)

def test_small_mlp_backprop_converges_without_warning():
    """Chapter 11.2: stable convergence and reproducible classification accuracy."""
    import warnings
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import accuracy_score

    X, y = make_moons(n_samples=220, noise=.15, random_state=11)
    train_X, test_X, train_y, test_y = train_test_split(
        X, y, test_size=.3, stratify=y, random_state=11
    )
    with warnings.catch_warnings(record=True) as logged:
        warnings.simplefilter("always", ConvergenceWarning)
        model = MLPClassifier(
            hidden_layer_sizes=(4,), solver="lbfgs",
            max_iter=1100, max_fun=30000, random_state=11
        ).fit(train_X, train_y)
    assert not any(issubclass(item.category, ConvergenceWarning) for item in logged)
    assert model.n_iter_ < 1100
    assert accuracy_score(test_y, model.predict(test_X)) >= .9
