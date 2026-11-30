"""Train-fitted, serializable audio feature representations for development."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from audio_ml import normalized


BLOCKS = {"timbre": np.r_[0:168, 192:200], "harmony": np.r_[168:192], "rhythm": np.r_[200:232]}
CANDIDATES = ("standard", "timbre", "harmony", "rhythm", "balanced", "pca64", "supervised_lda")


class FeatureRepresentation:
    def __init__(self, kind):
        if kind not in CANDIDATES:
            raise ValueError(f"Unknown representation: {kind}")
        self.kind = kind

    def fit(self, train_features, labels=None):
        scaler = StandardScaler().fit(train_features)
        self.mean, self.scale = scaler.mean_, scaler.scale_
        self.center, self.projection = np.zeros(train_features.shape[1]), np.eye(train_features.shape[1])
        standardized = scaler.transform(train_features)
        if self.kind == "pca64":
            reducer = PCA(n_components=min(64, *train_features.shape), whiten=True, svd_solver="full").fit(standardized)
            self.center = reducer.mean_
            self.projection = reducer.components_.T / np.sqrt(np.maximum(reducer.explained_variance_, 1e-10))
        elif self.kind == "supervised_lda":
            if labels is None:
                raise ValueError("Supervised LDA requires training labels")
            reducer = LinearDiscriminantAnalysis(solver="eigen", shrinkage=0.1).fit(standardized, labels)
            self.projection = reducer.scalings_[:, :len(reducer.classes_) - 1]
        return self

    def transform(self, features):
        z = (np.asarray(features) - self.mean) / self.scale
        if self.kind in BLOCKS:
            return normalized(z[:, BLOCKS[self.kind]])
        if self.kind == "balanced":
            return normalized(np.concatenate([normalized(z[:, indices]) for indices in BLOCKS.values()], axis=1))
        return normalized((z - self.center) @ self.projection)

    def save(self, path):
        np.savez(path, kind=self.kind, mean=self.mean, scale=self.scale, center=self.center, projection=self.projection)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as values:
            instance = cls(str(values["kind"]))
            for key in ("mean", "scale", "center", "projection"):
                setattr(instance, key, values[key].copy())
        return instance


def fuse(first, second, first_weight):
    """Unit-vector concatenation yields a convex combination of cosine scores."""
    if not 0 <= first_weight <= 1 or len(first) != len(second):
        raise ValueError("Fusion requires matching rows and a weight in [0, 1]")
    return normalized(np.concatenate([np.sqrt(first_weight) * normalized(first),
                                      np.sqrt(1 - first_weight) * normalized(second)], axis=1))


def identification_metrics(query_vectors, gallery_vectors, ids):
    """Match first and last, nonoverlapping song sections; identity is relevance."""
    if len(ids) != len(query_vectors) or len(ids) != len(gallery_vectors) or len(set(ids)) != len(ids):
        raise ValueError("Identification requires aligned, unique song IDs")
    scores = normalized(query_vectors) @ normalized(gallery_vectors).T
    ranking = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.argmax(ranking == np.arange(len(ids))[:, None], axis=1) + 1
    return {"queries": len(ids), "gallery": len(ids), "recall_at_1": float(np.mean(ranks <= 1)),
            "recall_at_5": float(np.mean(ranks <= 5)), "median_rank": float(np.median(ranks)),
            "mean_reciprocal_rank": float(np.mean(1 / ranks)),
            "per_query": [{"id": track_id, "rank": int(rank)} for track_id, rank in zip(ids, ranks)]}
