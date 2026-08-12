import numpy as np
import pytest
from pointworth import knn_shapley, rank_values


def test_values_have_training_length():
    X=np.array([[0.],[1.],[2.]]); y=np.array([0,0,1]); V=np.array([[.2],[1.8]]); vy=np.array([0,1])
    v=knn_shapley(X,y,V,vy,k=1); assert v.shape==(3,)


def test_near_correct_point_beats_mislabeled_neighbor():
    X=np.array([[0.0],[0.05],[1.0],[1.05]]); y=np.array([0,1,1,1]); V=np.array([[0.02],[1.02]]); vy=np.array([0,1])
    v=knn_shapley(X,y,V,vy,k=1)
    assert v[0] > v[1]


def test_ranking_direction():
    v=np.array([.2,-.1,.4]); assert rank_values(v).tolist()==[1,0,2]; assert rank_values(v,ascending=False).tolist()==[2,0,1]


def test_invalid_k_rejected():
    with pytest.raises(ValueError): knn_shapley(np.zeros((2,1)),np.zeros(2),np.zeros((1,1)),np.zeros(1),k=3)
