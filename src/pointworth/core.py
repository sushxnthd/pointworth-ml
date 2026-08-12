from __future__ import annotations

import numpy as np


def _validate(train_X, train_y, val_X, val_y, k):
    X=np.asarray(train_X,dtype=float); y=np.asarray(train_y); V=np.asarray(val_X,dtype=float); vy=np.asarray(val_y)
    if X.ndim!=2 or V.ndim!=2 or X.shape[1]!=V.shape[1]: raise ValueError("train_X and val_X must be 2D with matching feature counts")
    if len(X)!=len(y) or len(V)!=len(vy): raise ValueError("feature and label lengths do not match")
    if not 1 <= k <= len(X): raise ValueError("k must be between 1 and the number of training points")
    return X,y,V,vy


def knn_shapley(train_X, train_y, val_X, val_y, *, k: int = 5) -> np.ndarray:
    """Exact kNN-Shapley values for classification, averaged over validation points."""
    X,y,V,vy=_validate(train_X,train_y,val_X,val_y,k)
    n=len(X); values=np.zeros(n,dtype=float)
    for x_star, y_star in zip(V,vy):
        dist=np.sum((X-x_star)**2,axis=1)
        order=np.argsort(dist,kind="mergesort")
        phi=np.zeros(n,dtype=float)
        last=order[-1]
        phi[last]=float(y[last]==y_star)/n

        for pos in range(n-2,-1,-1):
            i=order[pos]; j=order[pos+1]; rank=pos+1
            delta=float(y[i]==y_star)-float(y[j]==y_star)
            phi[i]=phi[j]+delta*min(k,rank)/(k*rank)
        values += phi
    return values/max(len(V),1)


def rank_values(values: np.ndarray, *, ascending: bool = True) -> np.ndarray:
    v=np.asarray(values,dtype=float).reshape(-1)
    order=np.argsort(v,kind="mergesort")
    return order if ascending else order[::-1]
