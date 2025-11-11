import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform
from scipy.stats import multivariate_normal


def euclidean_distance(X, Y):
    """Calculate Euclidean distance between two arrays"""
    return np.sqrt(np.sum((X - Y) ** 2, axis=1))


class PCA:
    def __init__(self, n_components=2):
        """Initialize PCA dimensionality reduction"""
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
    
    def fit(self, X):
        """Fit PCA to data"""
        X = np.array(X)
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        cov_matrix = np.cov(X_centered.T)
        eigenvalues, eigenvectors = eigh(cov_matrix)
        
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        self.components_ = eigenvectors[:, :self.n_components].T
        self.explained_variance_ = eigenvalues[:self.n_components]
        self.explained_variance_ratio_ = eigenvalues[:self.n_components] / np.sum(eigenvalues)
        
        return self
    
    def transform(self, X):
        """Transform data to lower dimensions"""
        if self.components_ is None:
            raise ValueError("Model must be fitted before transformation")
        
        X = np.array(X)
        X_centered = X - self.mean_
        return X_centered @ self.components_.T
    
    def fit_transform(self, X):
        """Fit model and transform data"""
        return self.fit(X).transform(X)


class LDA:
    def __init__(self, n_components=2):
        """Initialize LDA dimensionality reduction"""
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.class_means_ = None
        self.explained_variance_ratio_ = None
    
    def fit(self, X, y):
        """Fit LDA to data with labels"""
        X = np.array(X)
        y = np.array(y)
        
        self.mean_ = np.mean(X, axis=0)
        classes = np.unique(y)
        n_classes = len(classes)
        
        if self.n_components > n_classes - 1:
            self.n_components = n_classes - 1
        
        within_class_scatter = np.zeros((X.shape[1], X.shape[1]))
        between_class_scatter = np.zeros((X.shape[1], X.shape[1]))
        
        self.class_means_ = {}
        for c in classes:
            X_c = X[y == c]
            self.class_means_[c] = np.mean(X_c, axis=0)
            within_class_scatter += np.cov(X_c.T) * (len(X_c) - 1)
        
        for c in classes:
            mean_diff = (self.class_means_[c] - self.mean_).reshape(-1, 1)
            n_c = np.sum(y == c)
            between_class_scatter += n_c * (mean_diff @ mean_diff.T)
        
        within_class_scatter /= (len(X) - n_classes)
        
        eigenvalues, eigenvectors = eigh(between_class_scatter, within_class_scatter)
        
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        self.components_ = eigenvectors[:, :self.n_components].T
        self.explained_variance_ratio_ = eigenvalues[:self.n_components] / np.sum(eigenvalues)
        
        return self
    
    def transform(self, X):
        """Transform data to lower dimensions"""
        if self.components_ is None:
            raise ValueError("Model must be fitted before transformation")
        
        X = np.array(X)
        X_centered = X - self.mean_
        return X_centered @ self.components_.T
    
    def fit_transform(self, X, y):
        """Fit model and transform data"""
        return self.fit(X, y).transform(X)


class TSNE:
    def __init__(self, n_components=2, perplexity=30.0, max_iters=1000, learning_rate=200.0, random_state=None):
        """Initialize t-SNE dimensionality reduction"""
        self.n_components = n_components
        self.perplexity = perplexity
        self.max_iters = max_iters
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.embedding_ = None
    
    def _compute_pairwise_affinities(self, X):
        """Compute pairwise affinities using Gaussian kernel"""
        distances = squareform(pdist(X, metric='euclidean'))
        n = X.shape[0]
        affinities = np.zeros((n, n))
        
        for i in range(n):
            beta = 1.0
            beta_min, beta_max = -np.inf, np.inf
            target_entropy = np.log(self.perplexity)
            
            for _ in range(50):
                dist_i = distances[i, np.concatenate((np.arange(i), np.arange(i+1, n)))]
                P = np.exp(-dist_i * beta)
                P_sum = np.sum(P)
                
                if P_sum == 0:
                    break
                
                P = P / P_sum
                entropy = -np.sum(P * np.log(P + 1e-10))
                entropy_diff = entropy - target_entropy
                
                if abs(entropy_diff) < 1e-5:
                    break
                
                if entropy_diff > 0:
                    beta_min = beta
                    if beta_max == np.inf:
                        beta *= 2
                    else:
                        beta = (beta + beta_max) / 2
                else:
                    beta_max = beta
                    if beta_min == -np.inf:
                        beta /= 2
                    else:
                        beta = (beta + beta_min) / 2
            
            P = np.exp(-distances[i] * beta)
            P[i] = 0
            P_sum = np.sum(P)
            if P_sum > 0:
                P = P / P_sum
            affinities[i] = P
        
        affinities = (affinities + affinities.T) / (2 * n)
        affinities = np.maximum(affinities, 1e-12)
        
        return affinities
    
    def _compute_low_dim_affinities(self, Y):
        """Compute low-dimensional affinities using t-distribution"""
        distances = squareform(pdist(Y, metric='euclidean'))
        n = Y.shape[0]
        Q = np.zeros((n, n))
        
        for i in range(n):
            dist_sq = distances[i] ** 2
            Q[i] = 1 / (1 + dist_sq)
            Q[i, i] = 0
        
        Q_sum = np.sum(Q)
        if Q_sum > 0:
            Q = Q / Q_sum
        
        Q = np.maximum(Q, 1e-12)
        return Q
    
    def fit_transform(self, X):
        """Fit t-SNE and transform data"""
        X = np.array(X)
        n_samples = X.shape[0]
        
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        P = self._compute_pairwise_affinities(X)
        
        Y = np.random.randn(n_samples, self.n_components) * 1e-4
        
        momentum = 0.5
        Y_prev = Y.copy()
        
        for iteration in range(self.max_iters):
            Q = self._compute_low_dim_affinities(Y)
            
            grads = np.zeros((n_samples, self.n_components))
            for i in range(n_samples):
                diff = Y[i] - Y
                dist_sq = np.sum(diff ** 2, axis=1)
                q_sum = np.sum(1 / (1 + dist_sq))
                
                for j in range(n_samples):
                    if i != j:
                        q_ij = (1 / (1 + dist_sq[j])) / q_sum
                        grads[i] += 4 * (P[i, j] - q_ij) * (Y[i] - Y[j]) / (1 + dist_sq[j])
            
            if iteration < 250:
                momentum = 0.5
            else:
                momentum = 0.8
            
            Y_update = Y - self.learning_rate * grads + momentum * (Y - Y_prev)
            Y_prev = Y.copy()
            Y = Y_update
            
            if iteration == 100:
                P = P / 4
        
        self.embedding_ = Y
        return Y


class UMAP:
    def __init__(self, n_components=2, n_neighbors=15, min_dist=0.1, spread=1.0, max_iters=200, random_state=None):
        """Initialize UMAP dimensionality reduction"""
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.spread = spread
        self.max_iters = max_iters
        self.random_state = random_state
        self.embedding_ = None
    
    def _compute_high_dim_affinities(self, X):
        """Compute high-dimensional affinities"""
        distances = squareform(pdist(X, metric='euclidean'))
        n = X.shape[0]
        
        affinities = np.zeros((n, n))
        for i in range(n):
            dist_i = distances[i]
            idx = np.argsort(dist_i)[1:self.n_neighbors + 1]
            
            rho_i = dist_i[idx[0]]
            sigma_i = 1.0
            
            for k in range(50):
                sum_val = np.sum(np.exp(-np.maximum(0, dist_i[idx] - rho_i) / sigma_i))
                if sum_val >= np.log2(self.n_neighbors):
                    break
                sigma_i *= 1.5
            
            for j in idx:
                if j != i:
                    affinities[i, j] = np.exp(-np.maximum(0, distances[i, j] - rho_i) / sigma_i)
        
        affinities = (affinities + affinities.T) / 2
        return affinities
    
    def _compute_low_dim_affinities(self, Y):
        """Compute low-dimensional affinities"""
        distances = squareform(pdist(Y, metric='euclidean'))
        a = 1.0 / (self.spread * self.min_dist)
        b = self.spread
        
        Q = 1 / (1 + a * distances ** (2 * b))
        np.fill_diagonal(Q, 0)
        
        Q_sum = np.sum(Q)
        if Q_sum > 0:
            Q = Q / Q_sum
        
        return Q
    
    def fit_transform(self, X):
        """Fit UMAP and transform data"""
        X = np.array(X)
        n_samples = X.shape[0]
        
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        P = self._compute_high_dim_affinities(X)
        
        Y = np.random.randn(n_samples, self.n_components) * 10
        
        a = 1.0 / (self.spread * self.min_dist)
        b = self.spread
        
        alpha = 1.0
        for iteration in range(self.max_iters):
            Q = self._compute_low_dim_affinities(Y)
            
            grads = np.zeros((n_samples, self.n_components))
            for i in range(n_samples):
                for j in range(n_samples):
                    if i != j:
                        diff = Y[i] - Y[j]
                        dist_sq = np.sum(diff ** 2)
                        
                        if dist_sq > 0:
                            q_ij = Q[i, j]
                            p_ij = P[i, j]
                            
                            coeff = 2 * a * b * dist_sq ** (b - 1) / (1 + a * dist_sq ** (2 * b))
                            grads[i] += (p_ij - q_ij) * coeff * diff
            
            Y = Y + alpha * grads
            
            if iteration == 100:
                alpha = alpha / 10
        
        self.embedding_ = Y
        return Y

