"""
Trains and evaluates a Support Vector Machine (SVM) classifier for patient
diagnosis based on features extracted from image segmentations.

This script uses raw area ratios as features and performs a grid search with
cross-validation to find the best SVM hyperparameters for classifying patients
into different diagnostic groups versus a healthy control group.
"""
import logging
import sys
from typing import List, Tuple, Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict)
from sklearn.svm import SVC

# Add parent directory to path to allow import of utils
sys.path.append('..')
from utils import setup_logging


def load_and_preprocess_data(filepath: str) -> pd.DataFrame | None:
    """
    Loads and preprocesses the final analysis data from a CSV file.
    
    Args:
        filepath: The path to the input CSV file.

    Returns:
        A preprocessed pandas DataFrame, or None if the file is not found.
    """
    try:
        df = pd.read_csv(filepath)
        logging.info(f"Successfully loaded data from '{filepath}'.")
    except FileNotFoundError:
        logging.error(f"The file '{filepath}' was not found.")
        return None
    
    df['Areas'] = df['Areas'].apply(eval)
    df.rename(columns={
        'patient_id': 'ID',
        'timestamp': 'TimeStamp',
        'Areas': 'Area_Sj',
        'pixel': 'Area_L'
    }, inplace=True)
    
    timestamp_order = [1, 5, 10, 15, 20]
    df['TimeStamp'] = pd.Categorical(df['TimeStamp'], categories=timestamp_order, ordered=True)
    df = df.sort_values(['ID', 'TimeStamp'])
    
    return df

def calculate_aj(sj_values: List[float], l_value: float) -> List[float]:
    """Calculates the area ratio Aj = Sj / L."""
    return [sj / l_value if l_value != 0 else 0 for sj in sj_values]

def create_feature_vectors(
    df: pd.DataFrame, 
    class_of_interest: str, 
    baseline_class: str = 'HC'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates feature vectors and labels for a specific binary comparison.

    Args:
        df: The preprocessed DataFrame.
        class_of_interest: The name of the positive class (e.g., 'BP').
        baseline_class: The name of the negative/baseline class (e.g., 'HC').

    Returns:
        A tuple of (feature_vectors, labels).
    """
    df_filtered = df[df['class'].isin([baseline_class, class_of_interest])].copy()
    df_filtered['target'] = df_filtered['class'].apply(lambda x: 0 if x == baseline_class else 1)

    grouped = df_filtered.groupby('ID')
    feature_vectors, labels = [], []
    
    for name, group in grouped:
        if len(group) != 5:
            logging.warning(f"Patient ID {name} has {len(group)} timestamps, expected 5. Skipping.")
            continue
            
        feature_vector = [val for _, row in group.iterrows() for val in calculate_aj(row['Area_Sj'], row['Area_L'])]
        feature_vectors.append(feature_vector)
        labels.append(group['target'].iloc[0])
        
    return np.array(feature_vectors), np.array(labels)

def get_svm_pipeline_and_grid() -> Tuple[Pipeline, List[Dict[str, Any]]]:
    """
    Defines the SVM pipeline with SMOTE and the hyperparameter grid for GridSearchCV.

    Returns:
        A tuple containing the scikit-learn pipeline and the parameter grid.
    """
    pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('svc', SVC(probability=True, random_state=42))
    ])
    
    param_grid = [
        {'smote__k_neighbors': [3, 5, 7], 'svc__kernel': ['linear'], 'svc__C': [0.01, 0.1, 1, 10, 100, 1000]},
        {'smote__k_neighbors': [3, 5, 7], 'svc__kernel': ['rbf'], 'svc__C': [0.1, 1, 10, 100, 1000], 'svc__gamma': [1, 0.1, 0.01, 0.001, 0.0001, 'scale']},
        {'smote__k_neighbors': [3, 5, 7], 'svc__kernel': ['poly'], 'svc__C': [0.1, 1, 10, 100], 'svc__degree': [2, 3, 4]}
    ]
    return pipeline, param_grid

def find_best_svm_and_evaluate(
    X: np.ndarray, 
    y: np.ndarray, 
    class_pair_name: str, 
    baseline_class: str = 'HC'
) -> pd.DataFrame | None:
    """
    Performs hyperparameter tuning for an SVM and evaluates the best model.

    Args:
        X: The feature matrix.
        y: The target labels.
        class_pair_name: The name of the positive class for reporting.
        baseline_class: The name of the negative class for reporting.

    Returns:
        A pandas DataFrame containing the classification report, or None if evaluation fails.
    """
    if len(X) == 0:
        logging.error(f"No feature vectors for {class_pair_name}. Cannot evaluate.")
        return None
        
    logging.info(f"--- Tuning and Evaluating: {baseline_class} vs. {class_pair_name} ---")
    
    pipeline, param_grid = get_svm_pipeline_and_grid()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(estimator=pipeline, param_grid=param_grid, scoring='balanced_accuracy', cv=cv, n_jobs=-1)
    grid_search.fit(X, y)
    
    best_pipeline = grid_search.best_estimator_
    
    logging.info(f"Best Parameters Found: {grid_search.best_params_}")
    logging.info(f"Best 5-Fold CV Balanced Accuracy: {grid_search.best_score_:.2f}")

    y_pred = cross_val_predict(best_pipeline, X, y, cv=cv)
    
    # --- Generate and Save Report ---
    report_dict = classification_report(y, y_pred, target_names=[baseline_class, class_pair_name], output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    logging.info(f"Classification Report:\n{pd.DataFrame(report_dict).transpose()}")
    
    # --- Calculate and Add Sensitivity/Specificity ---
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    sens_spec_data = {
        'sensitivity': {'precision': np.nan, 'recall': sensitivity, 'f1-score': np.nan, 'support': tp + fn},
        'specificity': {'precision': np.nan, 'recall': specificity, 'f1-score': np.nan, 'support': tn + fp}
    }
    report_df = pd.concat([report_df, pd.DataFrame.from_dict(sens_spec_data, orient='index')])
    report_df['comparison'] = f'{baseline_class}_vs_{class_pair_name}'

    # --- Generate and Save Confusion Matrix Plot ---
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[baseline_class, class_pair_name], yticklabels=[baseline_class, class_pair_name])
    plt.title(f'Confusion Matrix: {baseline_class} vs. {class_pair_name}')
    plt.ylabel('Actual'); plt.xlabel('Predicted')
    
    plot_filename = f'../../confusion_matrix_{baseline_class}_vs_{class_pair_name}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"Saved confusion matrix to {plot_filename}")

    return report_df

def main():
    """Main execution function."""
    setup_logging()
    
    FINAL_DATA_FILE = '../../final_analysis.csv'
    df = load_and_preprocess_data(FINAL_DATA_FILE)
    
    if df is not None:
        comparison_classes = ['BP', 'DP', 'SZ']
        all_reports = []
        
        for comp_class in comparison_classes:
            X, y = create_feature_vectors(df, comp_class)
            if X.size > 0:
                report_df = find_best_svm_and_evaluate(X, y, comp_class)
                if report_df is not None:
                    all_reports.append(report_df)
            else:
                logging.warning(f"Skipping {comp_class} due to no data.")
        
        if all_reports:
            final_report_df = pd.concat(all_reports)
            report_filename = '../../all_classification_reports.csv'
            final_report_df.to_csv(report_filename)
            logging.info(f"Successfully saved all classification reports to '{report_filename}'")

if __name__ == '__main__':
    main()
