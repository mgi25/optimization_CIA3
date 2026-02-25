import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# -----------------------------
# Helpers
# -----------------------------
def ensure_non_empty(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if mask.sum() == 0:
        mask[rng.integers(0, len(mask))] = 1
    return mask

def build_model(seed: int) -> Pipeline:
    # Logistic Regression is fast and easy to explain in a report
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="liblinear", max_iter=500, random_state=seed))
    ])

def wrapper_score_holdout(X, y, mask, seed: int) -> float:
    """
    Fast fitness evaluation (holdout split) used INSIDE the GA loop.
    """
    rng = np.random.default_rng(seed)
    mask = ensure_non_empty(mask.copy(), rng)

    Xs = X[:, mask.astype(bool)]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    (train_idx, val_idx), = splitter.split(Xs, y)

    model = build_model(seed)
    model.fit(Xs[train_idx], y[train_idx])
    acc = model.score(Xs[val_idx], y[val_idx])
    return float(acc)

def score_cv_final(X, y, mask, seed: int, folds: int = 5) -> float:
    """
    More reliable score for REPORTING: CV accuracy of the best subset from a run.
    """
    rng = np.random.default_rng(seed)
    mask = ensure_non_empty(mask.copy(), rng)

    Xs = X[:, mask.astype(bool)]
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    model = build_model(seed)
    scores = cross_val_score(model, Xs, y, cv=cv, scoring="accuracy")
    return float(scores.mean())


# -----------------------------
# GA operators
# -----------------------------
def tournament_select(pop, fit, k, rng):
    idx = rng.integers(0, len(pop), size=k)
    best = idx[np.argmax(fit[idx])]  # maximize fitness
    return pop[best].copy()

def uniform_crossover(p1, p2, rng):
    mask = rng.random(size=len(p1)) < 0.5
    child = np.where(mask, p1, p2).astype(np.int8)
    return child

def bitflip_mutation(child, pm, rng):
    flips = rng.random(size=len(child)) < pm
    child[flips] = 1 - child[flips]
    return child


# -----------------------------
# GA core
# -----------------------------
def run_ga_feature_selection(
    X, y, seed: int,
    pop_size: int = 60,
    generations: int = 50,
    pc: float = 0.85,
    pm: float = 0.02,
    elite: int = 1,
    tourney_k: int = 3,
    lam: float = 0.02
):
    """
    Returns:
      best_mask, best_fitness, best_holdout_acc, best_cv_acc, n_features_selected
    """
    rng = np.random.default_rng(seed)
    d = X.shape[1]

    # init population
    pop = (rng.random(size=(pop_size, d)) < 0.5).astype(np.int8)
    for i in range(pop_size):
        pop[i] = ensure_non_empty(pop[i], rng)

    cache = {}  # speed: avoid recomputing duplicates

    def fitness(mask: np.ndarray) -> float:
        key = mask.tobytes()
        if key in cache:
            return cache[key]

        acc = wrapper_score_holdout(X, y, mask, seed=seed)
        penalty = lam * (mask.sum() / d)
        val = acc - penalty
        cache[key] = val
        return val

    fit = np.array([fitness(ind) for ind in pop], dtype=float)

    for _ in range(generations):
        # elitism
        elite_idx = np.argsort(fit)[-elite:]
        elites = pop[elite_idx].copy()

        new_pop = np.empty_like(pop)
        new_pop[:elite] = elites

        # offspring
        for i in range(elite, pop_size):
            p1 = tournament_select(pop, fit, tourney_k, rng)
            p2 = tournament_select(pop, fit, tourney_k, rng)

            if rng.random() < pc:
                child = uniform_crossover(p1, p2, rng)
            else:
                child = p1.copy()

            child = bitflip_mutation(child, pm, rng)
            child = ensure_non_empty(child, rng)
            new_pop[i] = child

        pop = new_pop
        fit = np.array([fitness(ind) for ind in pop], dtype=float)

    best_idx = int(np.argmax(fit))
    best_mask = pop[best_idx].copy()

    # Report both: holdout-based fitness score and a CV score for the final report
    best_holdout_acc = wrapper_score_holdout(X, y, best_mask, seed=seed)
    best_cv_acc = score_cv_final(X, y, best_mask, seed=seed, folds=5)

    return {
        "best_mask": best_mask,
        "best_fitness": float(fit[best_idx]),
        "best_holdout_acc": float(best_holdout_acc),
        "best_cv_acc": float(best_cv_acc),
        "n_features": int(best_mask.sum())
    }


# -----------------------------
# Section 5: 30 independent runs
# -----------------------------
def run_30_experiments():
    data = load_breast_cancer()
    X = data.data
    y = data.target

    rows = []
    for run in range(1, 31):
        res = run_ga_feature_selection(
            X, y,
            seed=run,
            pop_size=60,
            generations=50,
            pc=0.85,
            pm=0.02,
            elite=1,
            tourney_k=3,
            lam=0.02
        )
        rows.append({
            "run": run,
            "best_cv_acc": res["best_cv_acc"],
            "best_holdout_acc": res["best_holdout_acc"],
            "n_features": res["n_features"]
        })

    df = pd.DataFrame(rows)

    summary = pd.DataFrame([{
        "metric": "best_cv_acc (30 runs)",
        "mean": df["best_cv_acc"].mean(),
        "median": df["best_cv_acc"].median(),
        "best": df["best_cv_acc"].max(),
        "worst": df["best_cv_acc"].min()
    }])

    print("\n--- Per-run results (copy if needed) ---")
    print(df.to_string(index=False))

    print("\n--- Section 5 Required Summary Table ---")
    print(summary.to_string(index=False))

    # Optional exports
    df.to_csv("ga_feature_selection_30runs.csv", index=False)
    summary.to_csv("ga_feature_selection_summary.csv", index=False)

if __name__ == "__main__":
    run_30_experiments()