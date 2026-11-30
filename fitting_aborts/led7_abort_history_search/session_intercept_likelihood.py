"""Integrated, trial-weighted logistic likelihood for one Gaussian random intercept per session."""
import numpy as np
from scipy.special import expit, logsumexp, roots_hermitenorm


class SessionInterceptLikelihood:
    def __init__(self, x, y, weights, sessions, ridge, nodes=9):
        self.x, self.y, self.weights, self.ridge = x, y, weights, ridge
        self.group, counts = np.unique(sessions, return_inverse=True, return_counts=True)[1:]
        assert np.all(np.diff(self.group) >= 0)
        self.starts = np.r_[0, counts.cumsum()[:-1]]
        self.nodes, node_weights = roots_hermitenorm(nodes)
        self.log_weights = np.log(node_weights / np.sqrt(2 * np.pi))

    def __call__(self, parameters):
        beta, sigma = parameters[:-1], parameters[-1]
        eta = self.x @ beta
        # Center integration on the conditional mode of z for each session, where b = sigma*z.
        mode = np.zeros(len(self.starts))
        for _ in range(60):
            prob = expit(eta + sigma * mode[self.group])
            gradient = sigma * np.add.reduceat(self.weights * (self.y - prob), self.starts) - mode
            curvature = 1 + sigma**2 * np.add.reduceat(self.weights * prob * (1 - prob), self.starts)
            step = np.clip(gradient / curvature, -1, 1)
            if np.max(np.abs(step)) < 1e-10:
                break
            mode += step
        else:
            raise RuntimeError("Session modes did not converge")
        scale = 1 / np.sqrt(curvature)
        z = mode[:, None] + scale[:, None] * self.nodes
        z_trial = z[self.group]
        linear = eta[:, None] + sigma * z_trial
        trial_loss = self.weights[:, None] * np.logaddexp(0., (1 - 2 * self.y[:, None]) * linear)
        log_terms = (self.log_weights + np.log(scale[:, None]) + 0.5 * (self.nodes**2 - z**2)
                     - np.add.reduceat(trial_loss, self.starts, axis=0))
        log_integral = logsumexp(log_terms, axis=1)
        posterior = np.exp(log_terms - log_integral[:, None])
        # Differentiate the integrated likelihood by averaging the conditional score.
        errors = self.weights[:, None] * (expit(linear) - self.y[:, None]) * posterior[self.group]
        beta_gradient = self.x.T @ errors.sum(axis=1)
        beta_gradient[1:] += self.ridge * beta[1:]
        loss = -log_integral.sum() + self.ridge * np.dot(beta[1:], beta[1:]) / 2
        gradient = np.r_[beta_gradient, np.sum(errors * z_trial)]
        return loss, gradient
