import numpy as np

class Kmeans:

    def __init__(self,n_clusters=8,max_iter = 300,tol=1e-4,random_state = None):
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state
        self.centroids = None
        self.label = None
        self.inertia =None
        self.iter_run = 0


    def pick_in_centroid(self,X,rng):
        rows ,cols = X.shape
        pick = np.zeros((self.n_clusters , cols),dtype=np.float32)

        pick[0] = X[rng.intergers(n_rows)]
        min_sq_dists = np.sum((X - pick[0]) ** 2,axis = 1)

        for i in range(1 ,self.k):
            dist_sum = min_sq_dists.sum()
            if dist_sum <= 0.0 : idx = rng.integers(rows)
            else:
                weight , idx = min_sq_dists / dist_sum , rng.choice(rows,p=weight)

            pick[i] = X[idx]

            dist_new = np.sum((X - pick[i]) ** 2, axis=1)
            min_sq_dists = min_sq_dists = np.minimum(min_sq_dists, dist_new)

        return pick


        