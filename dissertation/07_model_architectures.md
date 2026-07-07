# Chapter 7 — Model Architectures

*(Target: ~12 pages)*

## 7.1 Classical baselines and tuning
- L1 logistic regression (`shared/model_classical_logreg.py`), inner 3-fold
  GridSearchCV over C.
- RBF-SVM on 6-D PCA features (`v06/model_classical_svm.py`).
- Parameter-matched MLP (~1,600 params, `v06/model_classical_mlp.py`).
- Tuned XGBoost (`v06/model_classical_xgb.py`), grid over depth / estimators /
  learning rate / min-child-weight.

## 7.2 The data-reuploading VQC
- 4 qubits, 8 layers, learned per-layer linear encoding of all 16 features.
- Variational RZ/RX rotations + ring-CNOT entanglement.
- Multi-basis (X, Y, Z) measurement → 12 quantum features.
- Classical post-net: 12 → 64 → 1 with GELU + dropout + sigmoid.
- `v06/model_quantum_vqc.py`; PennyLane `default.qubit`, `diff_method="backprop"`.

## 7.3 Parameter-matching for fairness
- VQC ≈ 1,500 trainable params (512 encoding + 64 variational + ~900 post-net).
- MLP tuned to ≈ 1,600 params so capacity is comparable.
- XGBoost fairness via inner-CV hyperparameter tuning.

## 7.4 Quantum kernel method
- Fidelity kernel on PCA features feeding a classical SVM.
- `v06/model_quantum_kernel.py`.

## 7.5 Encoding variants for the ablation
- angle, dense-angle, amplitude, IQP, and data-reuploading.
- `v09/quantum_encodings.py`; encoding-agnostic VQC in `v09/model_quantum_vqc.py`.
