import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix
import seaborn as sns

def plot_roc_curves(y_true, y_pred_proba, model_names):
    plt.figure(figsize=(10, 8))
    
    for i, (name, pred) in enumerate(zip(model_names, y_pred_proba)):
        # Calculate ROC curve and ROC area for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for j in range(7):  # 7 classes
            fpr[j], tpr[j], _ = roc_curve(y_true == j, pred[:, j])
            roc_auc[j] = auc(fpr[j], tpr[j])
        
        # Plot ROC curve for each class
        plt.plot(fpr[0], tpr[0], label=f'{name} (AUC = {roc_auc[0]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for All Models')
    plt.legend(loc="lower right")
    plt.savefig('roc_curves.png')
    plt.close()

def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
    plt.close()

def plot_model_comparison(metrics, metric_name):
    plt.figure(figsize=(10, 6))
    models = list(metrics.keys())
    values = list(metrics.values())
    
    plt.bar(models, values)
    plt.title(f'{metric_name} Comparison Across Models')
    plt.xticks(rotation=45)
    plt.ylabel(metric_name)
    plt.tight_layout()
    plt.savefig(f'{metric_name.lower().replace(" ", "_")}_comparison.png')
    plt.close()

# Example usage:
if __name__ == "__main__":
    # This is a placeholder for the actual data
    # You would need to load your model predictions and true labels here
    y_true = np.array([...])  # Your true labels
    y_pred_proba = {
        'Neural Network': np.array([...]),
        'Decision Tree': np.array([...]),
        'Logistic Regression': np.array([...]),
        'KNN': np.array([...]),
        'Naive Bayes': np.array([...])
    }
    
    # Plot ROC curves
    plot_roc_curves(y_true, list(y_pred_proba.values()), list(y_pred_proba.keys()))
    
    # Plot confusion matrices
    for model_name, pred in y_pred_proba.items():
        plot_confusion_matrix(y_true, np.argmax(pred, axis=1), model_name)
    
    # Plot accuracy comparison
    accuracy_metrics = {
        'Neural Network': 0.9693,
        'Decision Tree': 0.9434,
        'Logistic Regression': 0.8738,
        'KNN': 0.7994,
        'Naive Bayes': 0.4968
    }
    plot_model_comparison(accuracy_metrics, 'Accuracy') 