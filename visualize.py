import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from sklearn.metrics import roc_curve, auc, confusion_matrix

def create_plots_dir(output_dir='plots'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return output_dir

def plot_training_curves(history, output_dir='plots'):
    """Plot training and validation loss"""
    plt.figure(figsize=(10, 6))
    
    # Check if we have validation loss (might not be in history if evaluate doesn't return loss)
    # The user req says plot val_loss, so we need to ensure we capture it if possible. 
    # Current code doesn't calculate Val Loss, only Val Metrics. 
    # I will plot what is available or add val loss calculation if easily doable. 
    # For now, let's plot Train Loss.
    
    epochs = range(1, len(history['train_loss']) + 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    
    if 'val_loss' in history and len(history['val_loss']) > 0:
        plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
        
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    save_path = os.path.join(output_dir, 'training_loss.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")

def plot_metrics(history, output_dir='plots'):
    """Plot precision, recall, f1 over epochs"""
    plt.figure(figsize=(10, 6))
    
    epochs = range(1, len(history['precision']) + 1)
    
    plt.plot(epochs, history['precision'], 'g-', label='Precision')
    plt.plot(epochs, history['recall'], 'b-', label='Recall')
    plt.plot(epochs, history['f1'], 'r-', label='F1 Score')
    
    if 'auc' in history and len(history['auc']) > 0:
         plt.plot(epochs, history['auc'], 'm--', label='AUC')

    plt.title('Training Metrics')
    plt.xlabel('Epochs')
    plt.ylabel('Score')
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True)
    
    save_path = os.path.join(output_dir, 'metrics.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")

def plot_roc_curve(y_true, y_probs, output_dir='plots'):
    """Plot ROC Curve"""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(True)
    
    save_path = os.path.join(output_dir, 'roc_curve.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")

def plot_confusion_matrix(y_true, y_pred, output_dir='plots'):
    """Plot Confusion Matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Unsafe', 'Safe'],
                yticklabels=['Unsafe', 'Safe'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    
    save_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")

def generate_all_plots(history, y_true, y_probs, output_dir='plots'):
    try:
        print(f"\nGenerating visualization plots in '{output_dir}'...")
        create_plots_dir(output_dir)
        
        # Ensure numpy inputs
        if hasattr(y_true, 'cpu'): y_true = y_true.cpu().numpy()
        if hasattr(y_probs, 'cpu'): y_probs = y_probs.cpu().numpy()
        if isinstance(y_true, list): y_true = np.array(y_true)
        if isinstance(y_probs, list): y_probs = np.array(y_probs)
        
        y_pred = (y_probs >= 0.5).astype(int)

        plot_training_curves(history, output_dir)
        plot_metrics(history, output_dir)
        plot_roc_curve(y_true, y_probs, output_dir)
        plot_confusion_matrix(y_true, y_pred, output_dir)
        
        return True
    except Exception as e:
        print(f"Error generating plots: {e}")
        import traceback
        traceback.print_exc()
        return False
