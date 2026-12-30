"""Step 1, actions -> tokens: k-means on single actions.

The transform decides which actions count as similar:
    raw     distance between the actions themselves
    smooth  distance between short moving averages of the actions
    whiten  distance after the covariance of the actions was removed, fully or in part
A token is always executed as one plain action, its row in `centers`.
"""
import numpy as np
from sklearn.cluster import KMeans


class Tokenizer:
    def __init__(self, config):
        self.config = config
        self.centers = None  # [codes, action_dim], the action that is executed for each token

    def fit(self, pieces, all_actions):
        """pieces: action arrays that passed the filter; all_actions: every demonstrated action."""
        c = self.config
        if c.fit_on == "kept":
            actions = np.concatenate(pieces)
        else:
            actions = all_actions
        if c.transform == "smooth":
            if c.fit_on != "kept":
                raise ValueError("smooth averages over neighbouring actions and needs fit_on: kept")
            features = np.concatenate([self._smooth(piece) for piece in pieces])
        else:
            features = actions
        if len(features) > c.fit_samples:
            rng = np.random.default_rng(c.seed)
            picked = rng.choice(len(features), c.fit_samples, replace=False)
            features, actions = features[picked], actions[picked]
        if c.transform == "whiten":
            self._fit_whitening(actions)
            features = self._whiten(actions)
        self.scale = features.std() if c.transform == "smooth" else 1.0
        self.kmeans = KMeans(c.codes, random_state=c.seed, n_init=c.n_init, max_iter=c.max_iter)
        self.kmeans.fit(features / self.scale)
        if c.transform == "smooth":  # the raw actions are the ones to execute, not their averages
            labels = self.kmeans.labels_
            centers = np.stack([actions[labels == code].astype(np.float64).mean(0)
                                for code in range(c.codes)])
        elif c.transform == "whiten":
            centers = self.mean + self.kmeans.cluster_centers_ @ self.unwhitening
        else:
            centers = self.kmeans.cluster_centers_
        self.centers = centers.astype(np.float32)
        if c.decode == "mean" and c.transform != "smooth":
            labels = self.encode(all_actions)
            self.centers = np.stack([
                all_actions[labels == code].mean(0) if (labels == code).any()
                else np.zeros(all_actions.shape[1]) for code in range(c.codes)])
        return self

    def encode(self, piece):
        """[T, action_dim] actions -> T tokens."""
        if self.config.transform == "smooth":
            piece = self._smooth(piece) / self.scale
        elif self.config.transform == "whiten":
            piece = self._whiten(piece)
        return self.kmeans.predict(piece).astype(np.int64)

    def _smooth(self, piece):
        """Centred moving average; the first and last action are repeated beyond the ends."""
        half = self.config.smooth_window // 2
        time = np.arange(len(piece))
        neighbours = [np.clip(time + shift, 0, len(piece) - 1) for shift in range(-half, half + 1)]
        return np.mean([piece[index].astype(np.float64) for index in neighbours], 0)

    def _fit_whitening(self, actions):
        """W = Q diag(m)^(1/2) Q', where Q and v are the eigenvectors and eigenvalues of the covariance
        and m mixes the raw metric (1 / mean v) with the fully whitened one (1 / v)."""
        c = self.config
        actions = actions.astype(np.float64)
        self.mean = actions.mean(0)
        covariance = np.cov(actions, rowvar=False)
        size = len(covariance)
        isotropic = np.trace(covariance) / size * np.eye(size)
        values, vectors = np.linalg.eigh(
            (1 - c.whiten_shrinkage) * covariance + c.whiten_shrinkage * isotropic)
        metric = (1 - c.whiten_strength) / values.mean() + c.whiten_strength / values
        self.whitening = vectors @ np.diag(metric ** 0.5) @ vectors.T
        self.unwhitening = vectors @ np.diag(metric ** -0.5) @ vectors.T

    def _whiten(self, actions):
        return (actions.astype(np.float64) - self.mean) @ self.whitening
