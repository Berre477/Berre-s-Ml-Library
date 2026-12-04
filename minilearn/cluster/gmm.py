import numpy as np

class GaussMix:

    def __init__(self,n_comp=3,max_iter=100,tol=1e-4,reg_c = 1e-6,seed=None):
        self.n_comp =int(n_comp)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = seed

        self.weights = None
        self.means = None
        self.variance = None
        self.converged = False
        self.lower_b = -(np.inf)