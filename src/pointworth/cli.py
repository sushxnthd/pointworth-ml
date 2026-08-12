import argparse, json
import numpy as np
from .core import knn_shapley, rank_values

def main():
    ap=argparse.ArgumentParser(description="Value training examples with exact kNN-Shapley")
    ap.add_argument("npz",help="NPZ with X_train,y_train,X_val,y_val"); ap.add_argument("--k",type=int,default=5); ap.add_argument("--bottom",type=int,default=20)
    args=ap.parse_args(); d=np.load(args.npz,allow_pickle=False)
    v=knn_shapley(d["X_train"],d["y_train"],d["X_val"],d["y_val"],k=args.k); idx=rank_values(v)[:args.bottom]
    print(json.dumps({"bottom_indices":idx.tolist(),"bottom_values":[float(v[i]) for i in idx],"mean":float(v.mean()),"min":float(v.min()),"max":float(v.max())},indent=2))
if __name__=="__main__": main()
