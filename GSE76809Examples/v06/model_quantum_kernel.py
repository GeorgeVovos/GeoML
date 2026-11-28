"""
Improved Quantum Kernel SVM for v06.

Key improvements over v04/v05:
1. Deeper feature map (depth=3) with all-to-all ZZ interactions
2. Uses all 6 PCA components efficiently
3. Adds a classical RBF SVM comparison on the same data (in model_classical_svm.py)
4. Projected quantum kernel variant for noise robustness

The quantum kernel computes:
    k(x1, x2) = |⟨0|U†(x2)·U(x1)|0⟩|²

where U(x) encodes feature interactions via ZZ entangling gates.
This naturally captures gene-gene interactions — each ZZ(x_i · x_j) gate
encodes the PRODUCT of two features into a quantum phase.
"""

import numpy as np
import pennylane as qml
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score


N_QUBITS = 6
DEPTH = 3


def create_feature_map_circuit():
    """
    Create an expressive ZZ feature map with all-to-all connectivity.
    
    Improvement over v04/v05: uses all-to-all ZZ interactions (not just ring)
    to capture ALL pairwise gene interactions, not just nearest-neighbor.
    """
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="numpy")
    def feature_map_overlap(x1, x2):
        """
        Compute |⟨φ(x1)|φ(x2)⟩|² via the swap test trick:
        Apply U(x1), then U†(x2), measure probability of |0...0⟩.
        """
        # U(x1): encode first sample
        _apply_feature_map(x1)
        # U†(x2): adjoint of encoding second sample
        qml.adjoint(_apply_feature_map)(x2)
        # Probability of returning to |0...0⟩ state
        return qml.probs(wires=range(N_QUBITS))

    def _apply_feature_map(x):
        """
        Expressive ZZ feature map with all-to-all connectivity.
        
        For each repetition:
          1. Hadamard layer (superposition)
          2. RZ(x_i) per qubit (single-feature encoding)
          3. All-to-all ZZ interactions: CNOT-RZ(x_i*x_j)-CNOT for all pairs
        """
        for d in range(DEPTH):
            # Hadamard layer
            for q in range(N_QUBITS):
                qml.Hadamard(wires=q)

            # Single-qubit feature encoding
            for q in range(N_QUBITS):
                qml.RZ(x[q], wires=q)

            # All-to-all ZZ interactions (captures ALL pairwise correlations)
            for i in range(N_QUBITS):
                for j in range(i + 1, N_QUBITS):
                    qml.CNOT(wires=[i, j])
                    qml.RZ(x[i] * x[j], wires=j)
                    qml.CNOT(wires=[i, j])

    return feature_map_overlap


def compute_kernel_matrix(X1, X2, circuit, symmetric=False):
    """
    Compute the quantum kernel matrix K[i,j] = |⟨φ(x1_i)|φ(x2_j)⟩|².

    The [0...0] probability after U(x1)·U†(x2) gives the overlap.

    symmetric=True (added for v10; requires X1 is X2) evaluates only the
    upper triangle and the diagonal and mirrors it, since the overlap is
    symmetric. It saves about 40% of the circuit executions of a fold.
    """
    n1, n2 = len(X1), len(X2)
    K = np.zeros((n1, n2))

    total = n1 * n2
    for i in range(n1):
        for j in range(i if symmetric else 0, n2):
            probs = circuit(X1[i], X2[j])
            K[i, j] = probs[0]  # Probability of |0...0⟩ state
            if symmetric:
                K[j, i] = K[i, j]

        if (i + 1) % 20 == 0:
            print(f"      Kernel computation: {(i+1)*n2}/{total} "
                  f"({100*(i+1)*n2/total:.1f}%)")

    return K


def train_quantum_kernel(fold_data, C=10.0, tune_C=False, C_values=None,
                         groups=None, symmetric_fast=False, random_state=2026):
    """
    Train quantum kernel SVM on a single fold.

    Uses PCA-projected data (6 features → 6 qubits).
    No SMOTE needed — SVM with balanced class weights handles imbalance.

    The other arguments were added for the corrected protocol of v10
    (November 2026); the defaults reproduce the earlier code, in which C is
    fixed at 10 while the RBF SVM is tuned.

    tune_C         : pick C from ``C_values`` (default 0.1, 1, 10, 100, the
        RBF SVM's grid) by inner 3-fold CV on the precomputed training kernel,
        scored by AUC, as the RBF SVM is tuned.
    groups         : patient of each training row; splits the inner folds by
        patient.
    symmetric_fast : evaluate only half of the symmetric training kernel.
    """
    X_train_pca = fold_data["X_train_pca"]
    X_val_pca = fold_data["X_val_pca"]
    y_train = fold_data["y_train"]
    y_val = fold_data["y_val"]

    print(f"    Computing quantum kernel ({len(X_train_pca)}×{len(X_train_pca)} train)...")
    circuit = create_feature_map_circuit()

    # Compute training kernel matrix
    K_train = compute_kernel_matrix(X_train_pca, X_train_pca, circuit,
                                    symmetric=symmetric_fast)

    # Symmetrize (numerical stability)
    if not symmetric_fast:
        K_train = (K_train + K_train.T) / 2

    # Compute test kernel matrix
    print(f"    Computing test kernel ({len(X_val_pca)}×{len(X_train_pca)})...")
    K_val = compute_kernel_matrix(X_val_pca, X_train_pca, circuit)

    # Train SVM with precomputed kernel.
    # probability=False because Platt scaling on a precomputed kernel runs an
    # internal 5-fold CV that is slow and produces probabilities that are not
    # monotonic with the SVM decision function — AUC is computed from
    # decision_function scores instead, which gives the correct ranking.
    svm = SVC(
        kernel='precomputed',
        C=C,
        class_weight='balanced',
        probability=False,
        random_state=2026,
    )
    if tune_C:
        # GridSearchCV slices a precomputed kernel on both axes (the SVC is
        # tagged pairwise), so each inner fold sees K[train][:, train].
        inner_cv = (3 if groups is None
                    else StratifiedGroupKFold(n_splits=3, shuffle=True,
                                              random_state=random_state))
        grid = GridSearchCV(svm, {"C": C_values or [0.1, 1.0, 10.0, 100.0]},
                            cv=inner_cv, scoring="roc_auc", n_jobs=1, refit=True)
        grid.fit(K_train, y_train, groups=groups)
        svm = grid.best_estimator_
        C = grid.best_params_["C"]
        print(f"    Quantum kernel best C={C}")
    else:
        svm.fit(K_train, y_train)

    # Score for AUC; sign for class label
    val_scores = svm.decision_function(K_val)
    val_preds = svm.predict(K_val)

    try:
        auc = roc_auc_score(y_val, val_scores)
    except ValueError:
        auc = 0.5

    acc = accuracy_score(y_val, val_preds)
    f1 = f1_score(y_val, val_preds, zero_division=0)

    print(f"    → AUC: {auc:.4f}, Acc: {acc:.4f}, F1: {f1:.4f}")

    return {
        "auc_roc": auc,
        "accuracy": acc,
        "f1_score": f1,
        "predictions": val_scores,
        "pred_binary": val_preds,
        "y_true": y_val,
        "best_params": {"C": C},
    }
