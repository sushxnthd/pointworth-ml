from pathlib import Path
import numpy as np


def main():
    rng = np.random.default_rng(9)
    X0 = rng.normal(loc=(-1, -1), scale=.55, size=(90, 2))
    X1 = rng.normal(loc=(1, 1), scale=.55, size=(90, 2))
    X_train = np.vstack([X0, X1])
    y_train = np.r_[np.zeros(90, int), np.ones(90, int)]
    noisy = rng.choice(len(y_train), 18, replace=False)
    y_train[noisy] = 1 - y_train[noisy]
    V0 = rng.normal(loc=(-1, -1), scale=.55, size=(60, 2))
    V1 = rng.normal(loc=(1, 1), scale=.55, size=(60, 2))
    X_val = np.vstack([V0, V1])
    y_val = np.r_[np.zeros(60, int), np.ones(60, int)]
    out = Path(__file__).with_name("valuation.npz")
    np.savez(out, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    print(out)


if __name__ == "__main__":
    main()
