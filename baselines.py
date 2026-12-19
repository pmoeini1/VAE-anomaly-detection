from sklearn.covariance import LedoitWolf


# fits one Gaussian to clean training windows; score = squared Mahalanobis distance
# (the Gaussian negative log-likelihood up to constants)
class MahalanobisBaseline:

    def fit(self, x):
        # Ledoit-Wolf shrinkage keeps the 48x48 covariance well-conditioned
        self.cov = LedoitWolf().fit(x)
        return self

    def score(self, x):
        return self.cov.mahalanobis(x)
