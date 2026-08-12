from pathlib import Path
import json, numpy as np
from pointworth import knn_shapley, rank_values

def main():
    rng=np.random.default_rng(55); n=220
    X0=rng.normal(loc=(-1,-1),scale=.55,size=(n//2,2)); X1=rng.normal(loc=(1,1),scale=.55,size=(n//2,2)); X=np.vstack([X0,X1]); y=np.r_[np.zeros(n//2,int),np.ones(n//2,int)]
    noisy=rng.choice(n,24,replace=False); y_corrupt=y.copy(); y_corrupt[noisy]=1-y_corrupt[noisy]
    V0=rng.normal(loc=(-1,-1),scale=.55,size=(80,2)); V1=rng.normal(loc=(1,1),scale=.55,size=(80,2)); V=np.vstack([V0,V1]); vy=np.r_[np.zeros(80,int),np.ones(80,int)]
    values=knn_shapley(X,y_corrupt,V,vy,k=7); bottom=rank_values(values)[:40]; hits=len(set(noisy)&set(bottom)); precision=hits/40
    result={"train_points":n,"corrupted":len(noisy),"bottom_k":40,"corrupted_in_bottom":hits,"precision_at_40":round(precision,4),"mean_corrupt_value":round(float(values[noisy].mean()),6),"mean_clean_value":round(float(np.delete(values,noisy).mean()),6)}
    assert precision >= .35
    assert result["mean_corrupt_value"] < result["mean_clean_value"]
    Path(__file__).with_name("results.json").write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2))
if __name__=="__main__": main()
