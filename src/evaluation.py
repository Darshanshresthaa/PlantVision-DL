from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,

    confusion_matrix,
    classification_report as sk_classification_report,

 
    matthews_corrcoef,
    top_k_accuracy_score,

    log_loss as sk_log_loss,
    roc_auc_score,

    roc_curve,
    precision_recall_curve,
    average_precision_score
)

from sklearn.preprocessing import label_binarize
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import numpy as np

def calculate_accuracy(actual_label,predicted_label):
        return accuracy_score(
            y_true=actual_label,
            y_pred=predicted_label
        )

def calaulate_precision_Score(actual_label,predicted_label):
        return precision_score(
            y_true=actual_label,
            y_pred=predicted_label,
            average='macro',
            zero_division=0
        )

def calculate_recall(actual_label,predicted_label):
        return recall_score(
            y_true=actual_label,
            y_pred=predicted_label,
            average='macro',
            zero_division=0
        )

def cacluate_f1(actual_label,predicted_label):
        return f1_score(
            y_true=actual_label,
            y_pred=predicted_label,
            average='macro',
            zero_division=0
        )

def balance_accuracy(actual_label,predicted_label):
        return balanced_accuracy_score(
            y_true=actual_label,
            y_pred=predicted_label,
        )

def confusion_metrix(actual_label,predicted_label):
        return confusion_matrix(
            y_true=actual_label,
            y_pred=predicted_label,
        )


def classification_report(actual_label,predicted_label):
        return sk_classification_report(
            y_true=actual_label,
            y_pred=predicted_label
        )



def matthew_corrcoeff(actual_label,predicted_label):
        return matthews_corrcoef(
            y_pred=predicted_label,
            y_true=actual_label
        )


def top_k_accuracy(probability,actual_value,k=2):

        top_k = top_k_accuracy_score(
            y_true=actual_value,
            y_score=probability.cpu().numpy(),
            k=k,
            labels=list(range(15))
        )

        return top_k


def log_loss(actual_label,probabilities):
        return sk_log_loss(
            y_true=actual_label,
            y_pred=probabilities,
            labels=list(range(15))
        )


def calculate_roc_auc(actual_label, probabilities):
        return roc_auc_score(
            y_true=actual_label,
            y_score=probabilities,
            labels=list(range(15)),
            multi_class="ovr",
            average="macro"
        )


def plot_roc_auc_curve(actual_label,probability):

        if isinstance(actual_label,torch.Tensor):
            actual_label = actual_label.detach().cpu().numpy()

        else:
            actual_label = actual_label


        if isinstance(probability,torch.Tensor):
            probability = probability.detach().cpu().numpy()

        else:
            probability = probability
     

        # onehit encoder on output class

        actual_binary = label_binarize(
            actual_label,
            classes=list(range(15))
        )

        plt.figure(figsize=(10,8))
        for class_idx in range(15):
            if len(np.unique(actual_binary[:, class_idx])) < 2:
                continue

            fpr, tpr, _ = roc_curve(
                actual_binary[:, class_idx],
                probability[:, class_idx]
            )

            plt.plot(fpr,tpr,label=f"Class {class_idx}")

        plt.plot([0, 1], [0, 1], "k--")

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Multiclass ROC Curves")
        plt.legend()
        plt.grid()
        plt.show()


def plot_precision_recall_curve(actual_label, probabilities):

        actual_label = np.asarray(actual_label)
        probabilities = np.asarray(probabilities)
        
        actual_binary = label_binarize(
            actual_label,
            classes=list(range(15))
        )

        plt.figure(figsize=(10, 7))

        for class_idx in range(15):

            if len(np.unique(actual_binary[:, class_idx])) < 2:
                continue

            precision, recall, _ = precision_recall_curve(
                actual_binary[:, class_idx],
                probabilities[:, class_idx]
            )

            ap = average_precision_score(
                actual_binary[:, class_idx],
                probabilities[:, class_idx]
            )

            plt.plot(
                recall,
                precision,
                label=f"Class {class_idx} (AP={ap:.2f})"
            )

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Multiclass Precision-Recall Curves")
        plt.legend(fontsize=8)
        plt.grid()
        plt.show()


   
def confusion_metrix_plot(confusion_metrix):
    
        plt.figure(figsize=(16, 12))
    
        sns.heatmap(
            confusion_metrix,
            annot=True,
            fmt="d",
            cmap="Blues"
        )
    
        plt.xlabel("Predicted Class")
        plt.ylabel("Actual Class")
        plt.title("Confusion Matrix - PlantVillage CNN")
    
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
    
        plt.tight_layout()
        plt.show()
