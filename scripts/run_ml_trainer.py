import sys
import io
from pathlib import Path

# Ensure UTF-8 output encoding for Windows console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass
if sys.stderr.encoding != 'utf-8':
    try:
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from src.ml.trainer import UniversalTrainer


def run_ml_pipeline():
    print("====================================")
    print("   UNIVERSAL MACHINE LEARNING TRAINER")
    print("====================================\n")

    # 1. Classification Run
    print("--- 1. CLASSIFICATION PIPELINE ---")
    cancer = load_breast_cancer()
    df_clf = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df_clf["target"] = cancer.target
    print(f"Loaded Breast Cancer Dataset: {df_clf.shape}")

    clf_trainer = UniversalTrainer(
        df=df_clf,
        target_column="target",
        problem_type="classification",
    )

    print("\nTraining & Evaluating Classification Models...")
    clf_res = clf_trainer.train_and_evaluate()
    print(clf_res[["model_name", "cv_score", "accuracy", "precision", "recall", "f1_score"]].to_string(index=False))

    print("\nHyperparameter Tuning Top Classification Models...")
    clf_tune = clf_trainer.tune_models(top_n=2)
    if not clf_tune.empty:
        print(clf_tune.to_string(index=False))

    print("\nTraining Classification Ensembles...")
    clf_ens = clf_trainer.train_ensembles()
    if not clf_ens.empty:
        print(clf_ens[["model_name", "accuracy", "f1_score"]].to_string(index=False))

    best_clf = clf_trainer.select_best_model()
    saved_clf_model = clf_trainer.save_best_model()
    print(f"\n★ BEST CLASSIFICATION MODEL: {best_clf.get('model_name')} (F1: {best_clf.get('test_metrics', {}).get('f1_score')})")
    print(f"   Saved model artifact to: {saved_clf_model}")

    clf_trainer.save_reports_and_visualizations()

    # 2. Regression Run
    print("\n--- 2. REGRESSION PIPELINE ---")
    diab = load_diabetes()
    df_reg = pd.DataFrame(diab.data, columns=diab.feature_names)
    df_reg["target"] = diab.target
    print(f"Loaded Diabetes Regression Dataset: {df_reg.shape}")

    reg_trainer = UniversalTrainer(
        df=df_reg,
        target_column="target",
        problem_type="regression",
    )

    print("\nTraining & Evaluating Regression Models...")
    reg_res = reg_trainer.train_and_evaluate()
    print(reg_res[["model_name", "cv_score", "mae", "rmse", "r2_score"]].to_string(index=False))

    print("\nHyperparameter Tuning Top Regression Models...")
    reg_tune = reg_trainer.tune_models(top_n=2)
    if not reg_tune.empty:
        print(reg_tune.to_string(index=False))

    print("\nTraining Regression Ensembles...")
    reg_ens = reg_trainer.train_ensembles()
    if not reg_ens.empty:
        print(reg_ens[["model_name", "mae", "r2_score"]].to_string(index=False))

    best_reg = reg_trainer.select_best_model()
    saved_reg_model = reg_trainer.save_best_model()
    print(f"\n★ BEST REGRESSION MODEL: {best_reg.get('model_name')} (R²: {best_reg.get('test_metrics', {}).get('r2_score')})")
    print(f"   Saved model artifact to: {saved_reg_model}")

    reg_trainer.save_reports_and_visualizations()

    print("\n====================================")
    print("Phase 3 ML Pipeline completed successfully.")
    print("Outputs saved under: reports/ml/")
    print("====================================")


if __name__ == "__main__":
    run_ml_pipeline()
