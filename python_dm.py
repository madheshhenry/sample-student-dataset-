import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from Orange.data import Domain

# Load input data
X = in_data.X
y = in_data.Y.astype(int)

# Feature names
names = [a.name for a in in_data.domain.attributes]
n_genes = X.shape[1]

# Genetic Algorithm settings
POP, GENS, P_CROSS, P_MUT = 12, 10, 0.8, 0.1
rng = np.random.default_rng(1)

# Cross-validation
cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=1
)

# Fitness function
def fitness(chrom):
    if chrom.sum() == 0:
        return 0.0
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(5)
    )
    acc = cross_val_score(
        model,
        X[:, chrom == 1],
        y,
        cv=cv
    ).mean()
    return acc - 0.005 * chrom.sum()

# Initial population
pop = rng.integers(0, 2, (POP, n_genes))

# Genetic Algorithm
for g in range(GENS):
    fit = np.array([fitness(c) for c in pop])
    print(
        "Generation %2d best = %.3f average = %.3f"
        % (g + 1, fit.max(), fit.mean())
    )

    # Elitism
    new = [pop[fit.argmax()].copy()]

    while len(new) < POP:
        # Parent selection
        i, j = rng.integers(0, POP, 2)
        p1 = pop[i] if fit[i] >= fit[j] else pop[j]

        i, j = rng.integers(0, POP, 2)
        p2 = pop[i] if fit[i] >= fit[j] else pop[j]

        # One-point crossover
        if n_genes >= 2 and rng.random() < P_CROSS:
            cut = rng.integers(1, n_genes)
            c1 = np.r_[
                p1[:cut],
                p2[cut:]
            ]
        else:
            c1 = p1.copy()

        # Mutation
        flip = rng.random(n_genes) < P_MUT
        c1 = np.where(flip, 1 - c1, c1)
        new.append(c1)

    pop = np.array(new)

# Find best chromosome
fit = np.array([fitness(c) for c in pop])
best = pop[fit.argmax()]

# Selected feature names
chosen = [
    n for n, b in zip(names, best)
    if b == 1
]

# Accuracy using all features
all_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(5)
)
all_acc = cross_val_score(
    all_model,
    X,
    y,
    cv=cv
).mean()

# Final selected subset accuracy
selected_acc = 0.0
if best.sum() > 0:
    selected_model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(5)
    )
    selected_acc = cross_val_score(
        selected_model,
        X[:, best == 1],
        y,
        cv=cv
    ).mean()

# Display results
print("\nBest chromosome:", best.tolist())
print("Selected features:", chosen)
print("kNN accuracy, all features: %.3f" % all_acc)
print(
    "kNN accuracy, selected subset: %.3f"
    % selected_acc
)

# Create output data
keep = [
    a for a, b in zip(in_data.domain.attributes, best)
    if b == 1
]
out_data = in_data.transform(
    Domain(
        keep,
        in_data.domain.class_vars,
        in_data.domain.metas
    )
)
