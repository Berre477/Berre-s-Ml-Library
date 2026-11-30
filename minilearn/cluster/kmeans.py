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

        pick[0] = X[rng.integers(rows)]
        min_sq_dists = np.sum((X - pick[0]) ** 2,axis = 1)

        for i in range(1 ,self.n_clusters):
            dist_sum = min_sq_dists.sum()
            if dist_sum <= 0.0 : idx = rng.integers(rows)
            else:
                weight = min_sq_dists / dist_sum
                idx = rng.choice(rows,p=weight)

            pick[i] = X[idx]

            dist_new = np.sum((X - pick[i]) ** 2, axis=1)
            min_sq_dists = np.minimum(min_sq_dists, dist_new)

        return pick


    def distances(self,X):
        diff = X[:, None, :] - self.centroids[None, :, :]
        return np.sum(diff ** 2, axis=2)


    def fit(self,X):
        X = np.asarray(X,dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[0] < self.n_clusters:
            raise ValueError("n_clusters must not exceed the number of samples")

        rng = np.random.default_rng(self.random_state)
        self.centroids = self.pick_in_centroid(X,rng)
        self.iter_run = 0

        for _ in range(self.max_iter):
            self.iter_run += 1
            label = np.argmin(self.distances(X),axis=1)

            new_centroids = self.centroids.copy()
            for j in range(self.n_clusters):
                members = X[label == j]
                if len(members) > 0:
                    new_centroids[j] = members.mean(axis=0)

            shift = np.sum((new_centroids - self.centroids) ** 2)
            self.centroids = new_centroids
            if shift <= self.tol:
                break

        dists = self.distances(X)
        self.label = np.argmin(dists,axis=1)
        self.inertia = float(np.sum(np.min(dists,axis=1)))
        return self


    def predict(self,X):
        if self.centroids is None:
            raise RuntimeError("Kmeans is not fitted yet")
        X = np.asarray(X,dtype=np.float32)
        return np.argmin(self.distances(X),axis=1)


    def fit_predict(self,X):
        return self.fit(X).label


    def transform(self,X):
        if self.centroids is None:
            raise RuntimeError("Kmeans is not fitted yet")
        X = np.asarray(X,dtype=np.float32)
        return np.sqrt(self.distances(X))
