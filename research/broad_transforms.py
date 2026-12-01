"""Small, serializable retrieval models; every fit receives training rows only."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.preprocessing import StandardScaler

from audio_ml import normalized


class RetrievalTransform:
    def __init__(self, kind, standardize=False):
        if kind not in ('raw', 'centered', 'white64', 'lda', 'nca'):
            raise ValueError('Unknown retrieval transform')
        self.kind, self.standardize = kind, standardize

    def fit(self, values, labels=None):
        x = np.asarray(values, dtype=np.float64)
        self.scale = np.ones(x.shape[1])
        self.offset = np.zeros(x.shape[1])
        if self.standardize:
            scaler = StandardScaler().fit(x)
            self.offset, self.scale = scaler.mean_, scaler.scale_
        z = (x - self.offset) / self.scale
        self.mean = np.zeros(x.shape[1]) if self.kind == 'raw' else z.mean(axis=0)
        self.matrix = np.eye(x.shape[1])
        if self.kind == 'white64':
            pca = PCA(n_components=min(64, len(x) - 1, x.shape[1]), svd_solver='full').fit(z)
            self.mean = pca.mean_
            regularizer = .1 * pca.explained_variance_.mean()
            self.matrix = pca.components_.T / np.sqrt(pca.explained_variance_ + regularizer + 1e-12)
        elif self.kind in ('lda', 'nca'):
            if labels is None: raise ValueError('Supervised metric learning requires labels')
            pca = PCA(n_components=min(32, len(x)-1, x.shape[1]), whiten=True, svd_solver='full').fit(z)
            self.mean = pca.mean_
            projection = pca.components_.T / np.sqrt(np.maximum(pca.explained_variance_, 1e-10))
            reduced = (z - self.mean) @ projection
            if self.kind == 'lda':
                learner = LinearDiscriminantAnalysis(solver='eigen', shrinkage=.1).fit(reduced, labels)
                self.matrix = projection @ learner.scalings_[:, :len(learner.classes_) - 1]
                self.iterations = 1
            else:
                learner = NeighborhoodComponentsAnalysis(n_components=min(16, reduced.shape[1]), max_iter=30,
                                                        random_state=42, init='pca').fit(reduced, labels)
                self.matrix = projection @ learner.components_.T
                self.iterations = int(learner.n_iter_)
        return self

    def transform(self, values):
        return normalized(((np.asarray(values) - self.offset) / self.scale - self.mean) @ self.matrix)

    def save(self, path):
        np.savez(path, kind=self.kind, standardize=self.standardize, offset=self.offset,
                 scale=self.scale, mean=self.mean, matrix=self.matrix, iterations=getattr(self, 'iterations', 0))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as values:
            result = cls(str(values['kind']), bool(values['standardize']))
            for key in ('offset', 'scale', 'mean', 'matrix'): setattr(result, key, values[key].copy())
            result.iterations = int(values['iterations'])
        return result
