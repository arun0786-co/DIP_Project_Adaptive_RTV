"""Artificial bee colony (Karaboga 2005) in the form Sun et al. (2022) give in
eqs. 29 to 32: every dimension moves, x_new = x + a * phi * (x - x_k) with
phi ~ U[-1, 1], onlookers pick sources with probability fitness / sum(fitness),
a scout replaces a source after `limit` failed trials. Maximises f."""

import numpy as np


def abc_maximize(f, lower, upper, n_pop=45, max_iter=100, limit=90, accel=1.0, seed=0):
    rng = np.random.default_rng(seed)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    dim = lower.size

    def random_source():
        return lower + rng.random(dim) * (upper - lower)

    X = np.array([random_source() for _ in range(n_pop)])
    fit = np.array([f(x) for x in X])
    trials = np.zeros(n_pop, dtype=int)
    n_evals = n_pop
    best = int(np.argmax(fit))
    best_x, best_f = X[best].copy(), fit[best]
    history = []

    def try_move(i):
        nonlocal n_evals
        k = rng.integers(n_pop - 1)
        k += k >= i  # partner k != i
        phi = accel * rng.uniform(-1.0, 1.0, dim)
        v = np.clip(X[i] + phi * (X[i] - X[k]), lower, upper)
        fv = f(v)
        n_evals += 1
        if fv >= fit[i]:
            X[i], fit[i], trials[i] = v, fv, 0
        else:
            trials[i] += 1

    for _ in range(max_iter):
        for i in range(n_pop):  # employed bees
            try_move(i)
        total = fit.sum()
        prob = fit / total if total > 0 else np.full(n_pop, 1.0 / n_pop)
        for i in rng.choice(n_pop, size=n_pop, p=prob):  # onlookers
            try_move(i)
        for i in np.flatnonzero(trials >= limit):  # scouts
            X[i] = random_source()
            fit[i] = f(X[i])
            trials[i] = 0
            n_evals += 1
        k = int(np.argmax(fit))
        if fit[k] > best_f:
            best_x, best_f = X[k].copy(), fit[k]
        history.append(best_f)
    return best_x, float(best_f), {"history": history, "n_evals": n_evals}
