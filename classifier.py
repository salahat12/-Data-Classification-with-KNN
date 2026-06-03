# ============================================================
#  Project 2 – Data Classification Using AI
#  DecodeLabs | Industrial Training Kit | Batch 2026
#  Algorithm : K-Nearest Neighbors (KNN)
#  Dataset   : Iris Benchmark (150 samples, 3 classes, 4 features)
# ============================================================

from sklearn.datasets         import load_iris
from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler
from sklearn.neighbors        import KNeighborsClassifier
from sklearn.metrics          import (classification_report,
                                      confusion_matrix,
                                      f1_score, accuracy_score)

# ── PHASE 1 : INPUT — Load & Understand the Dataset ─────────
print("=" * 60)
print("  PROJECT 2 — Data Classification Using AI (KNN)")
print("=" * 60)

iris      = load_iris()
X         = iris.data          # Features : sepal/petal length & width
y         = iris.target        # Labels   : 0=Setosa, 1=Versicolor, 2=Virginica
names     = iris.target_names

print(f"\n[DATASET]")
print(f"  Samples    : {X.shape[0]}")
print(f"  Features   : {X.shape[1]}  → {list(iris.feature_names)}")
print(f"  Classes    : {len(names)}  → {list(names)}")

# ── PHASE 2 : PROCESS — Split → Scale → Train ───────────────

# Step 1 — Train / Test Split  (80% train | 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"\n[SPLIT]")
print(f"  Training samples : {len(X_train)}")
print(f"  Testing  samples : {len(X_test)}")

# Step 2 — Feature Scaling (StandardScaler → mean=0, variance=1)
scaler   = StandardScaler()
X_train  = scaler.fit_transform(X_train)   # fit on train only
X_test   = scaler.transform(X_test)        # transform test with same scale
print(f"\n[SCALING]  StandardScaler applied → mean≈0, std≈1")

# Step 3 — Instantiate + Fit the KNN Model  (k=5)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
print(f"\n[MODEL]    KNeighborsClassifier fitted  (k=5)")

# ── PHASE 3 : OUTPUT — Predict & Validate ───────────────────
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
f1       = f1_score(y_test, predictions, average='weighted')
cm       = confusion_matrix(y_test, predictions)

print(f"\n[RESULTS]")
print(f"  Accuracy  : {accuracy * 100:.2f}%")
print(f"  F1 Score  : {f1:.4f}  (weighted)")

print(f"\n[CONFUSION MATRIX]")
print(f"  Rows = Actual | Cols = Predicted")
header = "         " + "  ".join(f"{n:>10}" for n in names)
print(header)
for i, row in enumerate(cm):
    print(f"  {names[i]:>10}  " + "  ".join(f"{v:>10}" for v in row))

print(f"\n[CLASSIFICATION REPORT]")
print(classification_report(y_test, predictions, target_names=names))

# ── BONUS : Predict a Single Custom Sample ──────────────────
print("[LIVE PREDICTION]")
sample        = [[5.1, 3.5, 1.4, 0.2]]          # typical Setosa
sample_scaled = scaler.transform(sample)
prediction    = model.predict(sample_scaled)
probability   = model.predict_proba(sample_scaled)

print(f"  Input features : {sample[0]}")
print(f"  Predicted class: {names[prediction[0]]}")
print(f"  Class probabilities: { {names[i]: round(p,2) for i,p in enumerate(probability[0])} }")
print("\n  ✅ Pipeline complete. Model trained, tested & validated.")
