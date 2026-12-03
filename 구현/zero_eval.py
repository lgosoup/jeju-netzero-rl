"""Fixed MPC (zero residual = R1*) vs old RL-1, both in the raw-C arbitrated world with theta0 (설계/28 공동학습 진단)."""
import numpy as np
import cotrain as C
if __name__ == "__main__":
    C._init(); C._G["pols"]["zero"] = lambda o: np.zeros(5, np.float32)
    th0, _ = C.theta0(); tr, va, te = C.splits()
    for p in ("zero", "old"):
        print(p, "val", round(C._eval((th0, p, va))[0], 2), "test", round(C._eval((th0, p, te))[0], 2), flush=True)
