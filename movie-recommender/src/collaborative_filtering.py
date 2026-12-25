"""
سیستم پیشنهاددهنده (Collaborative Filtering)

این فایل هسته مدل پیشنهاددهنده را پیاده می‌کند:
- تابع هزینه + گرادیان‌ها (cost/grad)
- آموزش مدل با بهینه‌ساز L-BFGS
- تولید پیش‌بینی امتیازها و Top-N پیشنهاد
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

@dataclass
class CFModel:
    X: np.ndarray       # (n_movies, n_factors)
    Theta: np.ndarray   # (n_users, n_factors)
    Y_mean: np.ndarray  # (n_movies, 1)
    n_movies: int
    n_users: int
    n_factors: int

def _unpack(params: np.ndarray, n_movies: int, n_users: int, n_factors: int) -> tuple[np.ndarray, np.ndarray]:
    X = params[: n_movies * n_factors].reshape(n_movies, n_factors)
    Theta = params[n_movies * n_factors :].reshape(n_users, n_factors)
    return X, Theta

def cofi_cost_grad(params: np.ndarray, Y: np.ndarray, R: np.ndarray, n_movies: int, n_users: int, n_factors: int, lam: float):
    X, Theta = _unpack(params, n_movies, n_users, n_factors)
    preds = X @ Theta.T  # (n_movies, n_users)
    err = (preds - Y) * R
    cost = 0.5 * np.sum(err ** 2)
    cost += 0.5 * lam * (np.sum(Theta ** 2) + np.sum(X ** 2))

    X_grad = err @ Theta + lam * X
    Theta_grad = err.T @ X + lam * Theta

    grad = np.concatenate([X_grad.ravel(), Theta_grad.ravel()])
    return float(cost), grad

def train_cf(Y_norm: np.ndarray, R: np.ndarray, Y_mean: np.ndarray, n_factors: int = 30, lam: float = 10.0, max_iter: int = 100, random_state: int = 42) -> CFModel:
    np.random.seed(random_state)
    n_movies, n_users = Y_norm.shape
    X0 = 0.1 * np.random.randn(n_movies, n_factors)
    Theta0 = 0.1 * np.random.randn(n_users, n_factors)
    init = np.concatenate([X0.ravel(), Theta0.ravel()])

    def fun(p):
        c, g = cofi_cost_grad(p, Y_norm, R, n_movies, n_users, n_factors, lam)
        return c, g

    res = minimize(fun, init, method="L-BFGS-B", jac=True, options={"maxiter": max_iter})
    X, Theta = _unpack(res.x, n_movies, n_users, n_factors)
    return CFModel(X=X, Theta=Theta, Y_mean=Y_mean, n_movies=n_movies, n_users=n_users, n_factors=n_factors)

def predict_ratings(model: CFModel) -> np.ndarray:
    # Add movie means back
    return model.X @ model.Theta.T + model.Y_mean

def recommend_for_user(model: CFModel, user_index0: int, already_rated_mask: np.ndarray, top_n: int = 10) -> list[int]:
    """Return top_n movie indices (0-based) for a given user, excluding already rated."""
    scores = (model.X @ model.Theta[user_index0].T + model.Y_mean.ravel())
    scores = scores.copy()
    scores[already_rated_mask.astype(bool)] = -np.inf
    top = np.argsort(-scores)[:top_n]
    return top.tolist()
