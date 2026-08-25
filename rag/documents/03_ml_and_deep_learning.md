# Phase 3 & 4: Machine Learning & Deep Learning (ANN & CNN)

## Classical Machine Learning Phase
- **Framework**: Scikit-Learn.
- **Implementation**: `src/ml/` (`trainer.py`, `model_registry.py`, `classification.py`, `regression.py`, `cross_validation.py`, `tuning.py`, `ensembles.py`, `evaluation.py`).
- **Benchmark Datasets**:
  - **Classification**: Scikit-learn Breast Cancer dataset (569 samples, 30 continuous features, binary target: Malignant vs. Benign).
  - **Regression**: Scikit-learn Diabetes dataset (442 samples, 10 physiological features).
- **Classification Models Implemented**:
  - Support Vector Classifier (SVC) — achieves top performance.
  - Random Forest Classifier.
  - Logistic Regression.
  - Decision Tree Classifier.
  - K-Nearest Neighbors (KNN).
  - Gradient Boosting Classifier.
  - Ensembles: Voting Classifier (Soft & Hard) and Stacking Classifier.
- **Regression Models Implemented**:
  - Linear Regression, Ridge Regression, Lasso Regression, Random Forest Regressor, Gradient Boosting Regressor, Support Vector Regressor (SVR).
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Mean Squared Error (MSE), R-squared ($R^2$).
- **Artifacts Saved**: Evaluation tables and confusion matrices under `reports/ml/` and model serializations under `models/trained/`.

## Deep Learning: Artificial Neural Network (ANN)
- **Framework**: TensorFlow 2.x & Keras.
- **Implementation**: `src/deep_learning/ann/` (`model.py`, `trainer.py`, `predictor.py`).
- **Dataset**: Tabular Breast Cancer diagnostic dataset with standard scaling (`StandardScaler`).
- **Architecture**:
  - Input Layer matching feature dimensionality (30 inputs).
  - Fully Connected (Dense) Hidden Layers with configurable units (e.g. 64, 32, 16) and Dropout regularization (rate: 0.2 - 0.3).
  - Output Layer: Single sigmoid neuron for binary probability prediction.
- **Supported Activations**: ReLU, LeakyReLU, ELU, Tanh, Sigmoid.
- **Supported Optimizers**: `adam`, `sgd`, `rmsprop`.
- **Key Features**:
  - Interactive training with live loss/accuracy curves.
  - Multi-optimizer benchmark comparing convergence speed, validation loss, and test accuracy.
  - Single-sample diagnostic probability prediction interface in the dashboard.

## Deep Learning: Convolutional Neural Network (CNN)
- **Framework**: TensorFlow 2.x & Keras.
- **Implementation**: `src/deep_learning/cnn/` (`model.py`, `trainer.py`, `augmentation.py`, `predictor.py`).
- **Dataset**: MNIST Handwritten Digits dataset (60,000 training images, 10,000 test images, 28x28 grayscale).
- **Architectures Compared**:
  - **Model A (Baseline CNN)**: Conv2D(32, (3,3), relu) -> MaxPooling2D((2,2)) -> Conv2D(64, (3,3), relu) -> MaxPooling2D((2,2)) -> Flatten -> Dense(128, relu) -> Dropout(0.5) -> Dense(10, softmax). Achieved **99.04%** test accuracy.
  - **Model B (Deep CNN / Alternate)**: Multi-stage convolutions with batch normalization and varying dropout rates.
- **Data Augmentation Pipeline**:
  - Random rotation (±10 degrees), width/height shifts (±10%), zoom range (±10%).
  - Comparison of accuracy and robustness between unaugmented and augmented training.
- **Interactive UI**: Real-time digit prediction from MNIST test split or custom uploaded digit images.
