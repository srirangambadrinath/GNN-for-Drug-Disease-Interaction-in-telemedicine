import torch
graph = torch.load('data/drug_ddi_graph.pt', weights_only=False)#!/usr/bin/env python
"""
================================================================================
GNN Training Script: Train GraphSAGE Model on Preprocessed Drug-Disease Data
================================================================================
Objective: Train the 3-layer GraphSAGE GNN to predict drug-disease interactions

Training Strategy:
  - Data: 80% train, 20% test
  - Loss: Binary Cross-Entropy (BinaryCrossEntropy)
  - Optimizer: Adam (lr=0.001)
  - Epochs: 50 (with early stopping at 85% precision)
  - Metrics: Precision, Recall, F1, Accuracy
  - Output: Trained model + performance reports

Teaching Points:
  - How training loop works
  - Why BCE for binary classification
  - Metric computation and interpretation
  - Early stopping strategy
  - Model serialization
================================================================================
"""

import torch
import torch.nn as nn
from torch.optim import Adam
import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pickle
import json
from datetime import datetime
from typing import Dict, Tuple, List

# Import custom modules
from graphsage_heterogeneous_gnn import GraphSAGEHeterogeneousGNN
from data_preprocessing import DataPreprocessingPipeline, load_hetero_graph


# ============================================================================
# SECTION 1: Data Loading and Preparation
# ============================================================================

class GNNDataLoader:
    """
    TEACHING POINT: Why a custom data loader?
    
    Standard PyTorch DataLoader expects tensors with consistent first dimension.
    But heterogeneous graphs have:
    - Different number of nodes per type
    - Complex edge structures
    - Variable batch sizes for link prediction
    
    Solution: Custom loader that handles graph-specific logic
    """
    
    def __init__(self, 
                 x_dict: Dict[str, torch.Tensor],
                 edge_index_dict: Dict[tuple, torch.Tensor],
                 drug_disease_pairs: List[Tuple[int, int]],
                 labels: torch.Tensor,
                 batch_size: int = 32,
                 shuffle: bool = True):
        """
        Args:
            x_dict: Node features {type: [num_nodes, feature_dim]}
            edge_index_dict: Edge indices {type: [2, num_edges]}
            drug_disease_pairs: List of (drug_id, disease_id) pairs
            labels: Array of labels (0 or 1) for each pair
            batch_size: Batch size for training
            shuffle: Whether to shuffle pairs before creating batches
        """
        self.x_dict = x_dict
        self.edge_index_dict = edge_index_dict
        self.drug_disease_pairs = torch.tensor(drug_disease_pairs, dtype=torch.long)
        self.labels = labels.float()
        self.batch_size = batch_size
        
        print(f"\n{'='*60}")
        print(f"Data Loader Initialized")
        print(f"{'='*60}")
        print(f"Total pairs: {len(self.drug_disease_pairs)}")
        print(f"Batch size: {batch_size}")
        print(f"Batches per epoch: {len(self)}")
        
        if shuffle:
            indices = torch.randperm(len(self.drug_disease_pairs))
            self.drug_disease_pairs = self.drug_disease_pairs[indices]
            self.labels = self.labels[indices]
            print(f"✓ Data shuffled")
    
    def __len__(self) -> int:
        """Number of batches"""
        return (len(self.drug_disease_pairs) + self.batch_size - 1) // self.batch_size
    
    def __iter__(self):
        """Iterate over batches"""
        for batch_idx in range(len(self)):
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, len(self.drug_disease_pairs))
            
            batch_pairs = self.drug_disease_pairs[start_idx:end_idx]
            batch_labels = self.labels[start_idx:end_idx]
            
            yield (
                self.x_dict,
                self.edge_index_dict,
                batch_pairs,
                batch_labels
            )


# ============================================================================
# SECTION 2: Training Class
# ============================================================================

class GNNTrainer:
    """
    TEACHING POINT: Encapsulating training logic
    
    Why a trainer class?
    - Separates concerns (model vs training loop)
    - Tracks training state (best loss, patience counter)
    - Implements early stopping
    - Computes and logs metrics
    - Handles checkpoint saving
    """
    
    def __init__(self,
                 model: nn.Module,
                 device: torch.device = torch.device('cpu'),
                 learning_rate: float = 0.001):
        """
        Args:
            model: GraphSAGEHeterogeneousGNN model
            device: torch.device (cpu or cuda)
            learning_rate: Initial learning rate
        """
        self.model = model.to(device)
        self.device = device
        
        # Loss function: Binary Cross-Entropy
        # TEACHING POINT: Why BCE?
        # - Output is binary (safe=1, unsafe=0)
        # - BCE handles probability outputs [0, 1]
        # - More suitable than MSE for classification
        self.loss_fn = nn.BCELoss()
        
        # Optimizer: Adam
        # TEACHING POINT: Why Adam?
        # - Adaptive learning rate per parameter
        # - Fast convergence
        # - Works well with sparse gradients
        # - Standard for modern deep learning
        self.optimizer = Adam(model.parameters(), lr=learning_rate)
        
        # Training state
        self.best_precision = 0.0
        self.best_epoch = 0
        self.patience = 10  # Early stopping patience
        self.patience_counter = 0
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        self.val_precisions = []
        self.val_recalls = []
        self.val_f1s = []
        self.val_accuracies = []
        self.val_aucs = []
        
        print(f"\n{'='*60}")
        print(f"Trainer Initialized")
        print(f"{'='*60}")
        print(f"Optimizer: Adam")
        print(f"Learning rate: {learning_rate}")
        print(f"Loss function: BCE (Binary Cross Entropy)")
        print(f"Device: {device}")
        print(f"Early stopping patience: {self.patience} epochs")
    
    def train_epoch(self, 
                   train_loader: GNNDataLoader) -> float:
        """
        Train for one epoch.
        
        TEACHING POINT: Training loop structure
        
        Steps:
        1. Model → training mode (enables dropout)
        2. For each batch:
           a. Zero gradients
           b. Forward pass (compute predictions)
           c. Compute loss
           d. Backward pass (compute gradients)
           e. Optimizer step (update weights)
        3. Return average loss
        
        Args:
            train_loader: Training data loader
        
        Returns:
            avg_loss: Average loss over all batches
        """
        self.model.train()  # Set to training mode
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (x_dict, edge_index_dict, batch_pairs, batch_labels) in enumerate(train_loader):
            # Move to device
            x_dict = {k: v.to(self.device) for k, v in x_dict.items()}
            edge_index_dict = {k: v.to(self.device) for k, v in edge_index_dict.items()}
            batch_pairs = batch_pairs.to(self.device)
            batch_labels = batch_labels.to(self.device)
            
            # ===== STEP 1: FORWARD PASS =====
            # TEACHING POINT: What happens in forward pass
            # - Input nodes get projected to hidden dimension
            # - Message passing layers aggregate neighbors
            # - Link prediction MLP classifies safety
            # - Output: probability for each drug-disease pair
            
            predictions = self.model(x_dict, edge_index_dict, batch_pairs)
            # predictions shape: [batch_size]
            
            # ===== STEP 2: COMPUTE LOSS =====
            # TEACHING POINT: Binary Cross Entropy
            # 
            # Formula: BCE = -[y*log(p) + (1-y)*log(1-p)]
            # 
            # Interpretation:
            # - If true label y=1, BCE = -log(p)
            #   → Penalizes low probability predictions
            #   → Encourages high outputs for positive samples
            #
            # - If true label y=0, BCE = -log(1-p)
            #   → Penalizes high probability predictions
            #   → Encourages low outputs for negative samples
            
            loss = self.loss_fn(predictions, batch_labels)
            
            # ===== STEP 3: BACKWARD PASS =====
            # TEACHING POINT: Gradient computation
            # 
            # loss.backward() computes:
            # - ∂loss/∂W for each weight matrix W
            # - ∂loss/∂b for each bias vector b
            # 
            # Chain rule automatically propagates through:
            # output → MLP → SAGE layers → input projections
            
            self.optimizer.zero_grad()  # Clear old gradients
            loss.backward()  # Compute new gradients
            
            # Gradient clipping: prevent exploding gradients
            # TEACHING POINT: Why gradient clipping?
            # - In deep networks, gradients can grow exponentially
            # - Can cause training instability (NaN losses)
            # - Clipping ||grad|| ≤ max_norm prevents this
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # ===== STEP 4: OPTIMIZER STEP =====
            # TEACHING POINT: Parameter update
            # 
            # Adam update rule:
            # 1. Compute exponential moving average of gradients (m)
            # 2. Compute exponential moving average of squared gradients (v)
            # 3. Update parameters: W := W - lr * m / (sqrt(v) + eps)
            # 
            # Effect: Each parameter gets adaptive learning rate
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def evaluate(self,
                val_loader: GNNDataLoader) -> Dict[str, float]:
        """
        Evaluate on validation set.
        
        TEACHING POINT: Evaluation vs Training
        
        Key differences:
        1. No gradient computation (faster, less memory)
        2. Dropout disabled (deterministic predictions)
        3. Metrics computed on full validation set
        4. No parameter updates
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            metrics: Dict of evaluation metrics
        """
        self.model.eval()  # Set to evaluation mode
        
        all_predictions = []
        all_labels = []
        total_loss = 0.0
        num_batches = 0
        
        # No gradients needed during evaluation
        with torch.no_grad():
            for x_dict, edge_index_dict, batch_pairs, batch_labels in val_loader:
                # Move to device
                x_dict = {k: v.to(self.device) for k, v in x_dict.items()}
                edge_index_dict = {k: v.to(self.device) for k, v in edge_index_dict.items()}
                batch_pairs = batch_pairs.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                # Forward pass
                predictions = self.model(x_dict, edge_index_dict, batch_pairs)
                
                # Compute loss
                loss = self.loss_fn(predictions, batch_labels)
                total_loss += loss.item()
                num_batches += 1
                
                # Store for metric computation
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        # ===== METRIC COMPUTATION =====
        # TEACHING POINT: Understanding classification metrics
        
        # Convert probabilities to binary predictions (threshold=0.5)
        binary_predictions = (all_predictions >= 0.5).astype(int)
        
        # Precision = TP / (TP + FP)
        # TEACHING POINT: What it measures
        # - Of all positive predictions, how many were correct?
        # - High precision = low false positive rate
        # - Important for avoiding wrong drug recommendations
        precision = precision_score(all_labels, binary_predictions, zero_division=0)
        
        # Recall = TP / (TP + FN)
        # TEACHING POINT: What it measures
        # - Of all true positives, how many did we find?
        # - High recall = low false negative rate
        # - Important for not missing effective drugs
        recall = recall_score(all_labels, binary_predictions, zero_division=0)
        
        # F1 = 2 * (precision * recall) / (precision + recall)
        # TEACHING POINT: Harmonic mean
        # - Balances precision and recall
        # - Useful when both matter equally
        f1 = f1_score(all_labels, binary_predictions, zero_division=0)
        
        # Accuracy = (TP + TN) / (TP + TN + FP + FN)
        # TEACHING POINT: Not always the best metric
        # - Can be misleading with class imbalance
        # - Here: ok because roughly balanced
        accuracy = accuracy_score(all_labels, binary_predictions)
        
        # AUC = Area Under ROC Curve
        # TEACHING POINT: Probability-based metric
        # - Evaluates ranking of predictions
        # - Threshold-independent
        # - 1.0 = perfect, 0.5 = random
        try:
            auc = roc_auc_score(all_labels, all_predictions)
        except:
            auc = 0.5
        
        avg_loss = total_loss / num_batches
        
        metrics = {
            'loss': avg_loss,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': accuracy,
            'auc': auc,
            'predictions': all_predictions,
            'labels': all_labels,
            'binary_predictions': binary_predictions
        }
        
        return metrics
    
    def train(self,
             train_loader: GNNDataLoader,
             val_loader: GNNDataLoader,
             epochs: int = 50,
             target_precision: float = 0.85):
        """
        Full training loop with early stopping.
        
        TEACHING POINT: Training loop with monitoring
        
        Algorithm:
        For each epoch:
          1. Train on training set
          2. Evaluate on validation set
          3. If precision > best_precision, save model
          4. If no improvement for 'patience' epochs, stop early
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Maximum number of epochs
            target_precision: Target precision (stop when reached)
        """
        print(f"\n{'='*70}")
        print(f"STARTING TRAINING")
        print(f"{'='*70}")
        print(f"Target precision: {target_precision:.1%}")
        print(f"Max epochs: {epochs}")
        print(f"Early stopping patience: {self.patience} epochs\n")
        
        for epoch in range(1, epochs + 1):
            # ===== TRAIN PHASE =====
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # ===== VALIDATION PHASE =====
            metrics = self.evaluate(val_loader)
            val_loss = metrics['loss']
            precision = metrics['precision']
            recall = metrics['recall']
            f1 = metrics['f1']
            accuracy = metrics['accuracy']
            auc = metrics['auc']
            
            self.val_losses.append(val_loss)
            self.val_precisions.append(precision)
            self.val_recalls.append(recall)
            self.val_f1s.append(f1)
            self.val_accuracies.append(accuracy)
            self.val_aucs.append(auc)
            
            # ===== PROGRESS DISPLAY =====
            # TEACHING POINT: Monitoring training progress
            
            status = "→"  # Default: no improvement
            if precision > self.best_precision:
                self.best_precision = precision
                self.best_epoch = epoch
                self.patience_counter = 0
                status = "✓"  # Improvement
                
                # Save best model
                self.save_checkpoint(f"model_best.pt")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    status = "⊗"  # Early stop
            
            # Print epoch summary
            print(f"Epoch {epoch:3d}/{epochs} {status}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Precision:  {precision:.4f} (best: {self.best_precision:.4f})")
            print(f"  Recall:     {recall:.4f}")
            print(f"  F1 Score:   {f1:.4f}")
            print(f"  Accuracy:   {accuracy:.4f}")
            print(f"  AUC:        {auc:.4f}")
            
            # Check stopping criteria
            if precision >= target_precision:
                print(f"\n✨ TARGET PRECISION REACHED: {precision:.1%}")
                break
            
            if self.patience_counter >= self.patience:
                print(f"\n⊗ EARLY STOPPING: No improvement for {self.patience} epochs")
                break
        
        # ===== TRAINING COMPLETE =====
        print(f"\n{'='*70}")
        print(f"TRAINING COMPLETE")
        print(f"{'='*70}")
        print(f"Best precision: {self.best_precision:.4f} (Epoch {self.best_epoch})")
        print(f"Total epochs: {epoch}")
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint"""
        torch.save({
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'best_precision': self.best_precision,
            'epoch': self.best_epoch
        }, filepath)
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.best_precision = checkpoint['best_precision']
        self.best_epoch = checkpoint['epoch']


# ============================================================================
# SECTION 3: Visualization and Reporting
# ============================================================================

def plot_confusion_matrix(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         filename: str = "confusion_matrix.png"):
    """
    Generate and save confusion matrix visualization.
    
    TEACHING POINT: Confusion matrix interpretation
    
    [[TN  FP]      True Negatives (Correct unsafe predictions)
     [FN  TP]]     False Positives (Incorrectly predicted safe)
                   False Negatives (Incorrectly predicted unsafe)
                   True Positives (Correct safe predictions)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Unsafe', 'Safe'],
                yticklabels=['Unsafe', 'Safe'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix: Drug-Disease Interactions')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"✓ Confusion matrix saved to {filename}")
    plt.close()


def plot_training_history(trainer: GNNTrainer,
                         filename: str = "training_history.png"):
    """
    Plot training history: loss and metrics over epochs.
    
    TEACHING POINT: Understanding training curves
    
    Good signs:
    - Training loss decreases
    - Validation loss decreases (no overfitting)
    - Metrics improve steadily
    
    Bad signs:
    - Training loss plateaus
    - Validation loss increases (overfitting)
    - Large gap between train and val loss
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = range(1, len(trainer.train_losses) + 1)
    
    # Loss curves
    axes[0, 0].plot(epochs, trainer.train_losses, label='Train Loss', marker='o')
    axes[0, 0].plot(epochs, trainer.val_losses, label='Val Loss', marker='s')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Precision, Recall, F1
    axes[0, 1].plot(epochs, trainer.val_precisions, label='Precision', marker='o')
    axes[0, 1].plot(epochs, trainer.val_recalls, label='Recall', marker='s')
    axes[0, 1].plot(epochs, trainer.val_f1s, label='F1', marker='^')
    axes[0, 1].axhline(y=0.85, color='r', linestyle='--', label='Target (85%)')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Score')
    axes[0, 1].set_title('Precision, Recall, F1')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim([0, 1])
    
    # Accuracy and AUC
    axes[1, 0].plot(epochs, trainer.val_accuracies, label='Accuracy', marker='o')
    axes[1, 0].plot(epochs, trainer.val_aucs, label='AUC', marker='s')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Accuracy and AUC')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim([0, 1])
    
    # Performance summary
    axes[1, 1].axis('off')
    summary_text = f"""
    TRAINING SUMMARY
    
    Best Precision: {trainer.best_precision:.4f}
    Best Epoch: {trainer.best_epoch}
    
    Final Metrics:
    • Precision: {trainer.val_precisions[-1]:.4f}
    • Recall: {trainer.val_recalls[-1]:.4f}
    • F1: {trainer.val_f1s[-1]:.4f}
    • Accuracy: {trainer.val_accuracies[-1]:.4f}
    • AUC: {trainer.val_aucs[-1]:.4f}
    
    Target: Precision ≥ 0.85
    Status: {'✓ ACHIEVED' if trainer.best_precision >= 0.85 else '⚠ NOT REACHED'}
    """
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
                   fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"✓ Training history saved to {filename}")
    plt.close()


# ============================================================================
# SECTION 4: Main Training Script
# ============================================================================

def main():
    """
    Complete training pipeline.
    
    TEACHING POINT: End-to-end training workflow
    
    Steps:
    1. Load preprocessed data
    2. Create data loaders
    3. Initialize model
    4. Set up trainer
    5. Train with early stopping
    6. Evaluate on test set
    7. Generate reports
    8. Save model
    """
    
    print("\n" + "="*70)
    print("GNN TRAINING PIPELINE")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n📊 Device: {device}")
    
    # ===== STEP 1: LOAD DATA =====
    print(f"\n{'='*70}")
    print("STEP 1: LOADING PREPROCESSED DATA")
    print("="*70)
    
    try:
        heterograph, metadata = load_hetero_graph()
        print(f"✓ Loaded preprocessed graph")
        print(f"  Drugs: {metadata['num_drugs']}")
        print(f"  Diseases: {metadata['num_diseases']}")
        print(f"  Symptoms: {metadata.get('num_symptoms', 20)}")
        print(f"  Interactions: {metadata['num_interactions']}")
        print(f"  Rare diseases: {metadata['num_rare_diseases']}")
    except Exception as e:
        print(f"⚠ Could not load preprocessed data: {e}")
        print(f"Preprocessing first...")
        pipeline = DataPreprocessingPipeline()
        heterograph, metadata = pipeline.run()
    
    # Convert HeteroData to dict format
    x_dict = {
        'drug': heterograph['drug'].x,
        'disease': heterograph['disease'].x,
        'symptom': heterograph['symptom'].x if 'symptom' in heterograph else torch.randn(20, 15)
    }
    
    edge_index_dict = {}
    for edge_type in heterograph.edge_types:
        edge_index_dict[edge_type] = heterograph[edge_type].edge_index
    
    # ===== STEP 2: CREATE TRAINING PAIRS & LABELS =====
    print(f"\n{'='*70}")
    print("STEP 2: CREATING TRAINING PAIRS AND LABELS")
    print("="*70)
    
    # Collect safe edges (label=1)
    safe_pairs = []
    safe_labels = []
    if ('drug', 'interact_safe', 'disease') in edge_index_dict:
        safe_edge_index = edge_index_dict[('drug', 'interact_safe', 'disease')]
        safe_pairs = safe_edge_index.t().tolist()
        safe_labels = [1] * len(safe_pairs)
    
    # Collect unsafe edges (label=0)
    unsafe_pairs = []
    unsafe_labels = []
    if ('drug', 'interact_unsafe', 'disease') in edge_index_dict:
        unsafe_edge_index = edge_index_dict[('drug', 'interact_unsafe', 'disease')]
        unsafe_pairs = unsafe_edge_index.t().tolist()
        unsafe_labels = [0] * len(unsafe_pairs)
    
    # Combine
    all_pairs = safe_pairs + unsafe_pairs
    all_labels = torch.tensor(safe_labels + unsafe_labels, dtype=torch.float32)
    
    print(f"✓ Created training pairs:")
    print(f"  Safe interactions: {len(safe_pairs)}")
    print(f"  Unsafe interactions: {len(unsafe_pairs)}")
    print(f"  Total: {len(all_pairs)}")
    
    # ===== STEP 3: TRAIN/TEST SPLIT =====
    print(f"\n{'='*70}")
    print("STEP 3: TRAIN/TEST SPLIT (80/20)")
    print("="*70)
    
    # Shuffle
    indices = torch.randperm(len(all_pairs))
    all_pairs = [all_pairs[i] for i in indices]
    all_labels = all_labels[indices]
    
    # Split
    split_idx = int(0.8 * len(all_pairs))
    train_pairs = all_pairs[:split_idx]
    train_labels = all_labels[:split_idx]
    test_pairs = all_pairs[split_idx:]
    test_labels = all_labels[split_idx:]
    
    print(f"✓ Data split:")
    print(f"  Train: {len(train_pairs)} pairs ({len(train_pairs)/len(all_pairs)*100:.1f}%)")
    print(f"    Safe: {train_labels.sum().item():.0f}")
    print(f"    Unsafe: {(1-train_labels).sum().item():.0f}")
    print(f"  Test: {len(test_pairs)} pairs ({len(test_pairs)/len(all_pairs)*100:.1f}%)")
    print(f"    Safe: {test_labels.sum().item():.0f}")
    print(f"    Unsafe: {(1-test_labels).sum().item():.0f}")
    
    # ===== STEP 4: CREATE DATA LOADERS =====
    print(f"\n{'='*70}")
    print("STEP 4: CREATE DATA LOADERS")
    print("="*70)
    
    train_loader = GNNDataLoader(
        x_dict, edge_index_dict, train_pairs, train_labels,
        batch_size=32, shuffle=True
    )
    
    test_loader = GNNDataLoader(
        x_dict, edge_index_dict, test_pairs, test_labels,
        batch_size=32, shuffle=False
    )
    
    # ===== STEP 5: INITIALIZE MODEL =====
    print(f"\n{'='*70}")
    print("STEP 5: INITIALIZE GRAPHSAGE MODEL")
    print("="*70)
    
    model = GraphSAGEHeterogeneousGNN(
        input_dims={
            'drug': x_dict['drug'].shape[1],
            'disease': x_dict['disease'].shape[1],
            'symptom': x_dict['symptom'].shape[1]
        },
        hidden_dim=64,
        num_layers=3,
        dropout=0.3,
        aggregation_method='mean'
    )
    
    # Set rare diseases
    rare_indices = [int(idx) for idx in range(metadata['num_rare_diseases'])]
    model.set_rare_diseases(metadata['num_diseases'], rare_indices)
    
    # ===== STEP 6: INITIALIZE TRAINER =====
    print(f"\n{'='*70}")
    print("STEP 6: INITIALIZE TRAINER")
    print("="*70)
    
    trainer = GNNTrainer(model, device=device, learning_rate=0.001)
    
    # ===== STEP 7: TRAIN MODEL =====
    print(f"\n{'='*70}")
    print("STEP 7: TRAINING")
    print("="*70)
    
    trainer.train(train_loader, test_loader, epochs=50, target_precision=0.85)
    
    # ===== STEP 8: FINAL EVALUATION =====
    print(f"\n{'='*70}")
    print("STEP 8: FINAL EVALUATION ON TEST SET")
    print("="*70)
    
    test_metrics = trainer.evaluate(test_loader)
    
    print(f"\n✓ Test Set Performance:")
    print(f"  Loss: {test_metrics['loss']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall: {test_metrics['recall']:.4f}")
    print(f"  F1 Score: {test_metrics['f1']:.4f}")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  AUC: {test_metrics['auc']:.4f}")
    
    # ===== STEP 9: CONFUSION MATRIX =====
    print(f"\n{'='*70}")
    print("STEP 9: CONFUSION MATRIX")
    print("="*70)
    
    cm = confusion_matrix(test_metrics['labels'], test_metrics['binary_predictions'])
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives (TN): {tn:3d}  [Correctly predicted unsafe]")
    print(f"  False Positives (FP): {fp:3d}  [Incorrectly predicted safe]")
    print(f"  False Negatives (FN): {fn:3d}  [Incorrectly predicted unsafe]")
    print(f"  True Positives (TP): {tp:3d}  [Correctly predicted safe]")
    
    print(f"\nDetailed Classification Report:")
    print(classification_report(
        test_metrics['labels'],
        test_metrics['binary_predictions'],
        target_names=['Unsafe', 'Safe']
    ))
    
    # ===== STEP 10: VISUALIZATION =====
    print(f"\n{'='*70}")
    print("STEP 10: GENERATING VISUALIZATIONS")
    print("="*70)
    
    plot_confusion_matrix(
        test_metrics['labels'],
        test_metrics['binary_predictions'],
        'confusion_matrix.png'
    )
    
    plot_training_history(trainer, 'training_history.png')
    
    # ===== STEP 11: SAVE MODEL =====
    print(f"\n{'='*70}")
    print("STEP 11: SAVING MODEL AND METADATA")
    print("="*70)
    
    trainer.save_checkpoint('trained_gnn_model.pt')
    print(f"✓ Model saved to trained_gnn_model.pt")
    
    # Save metadata
    metadata_dict = {
        'timestamp': datetime.now().isoformat(),
        'model_config': {
            'input_dims': {
                'drug': x_dict['drug'].shape[1],
                'disease': x_dict['disease'].shape[1],
                'symptom': x_dict['symptom'].shape[1]
            },
            'hidden_dim': 64,
            'num_layers': 3,
            'dropout': 0.3
        },
        'training_config': {
            'epochs': trainer.best_epoch,
            'batch_size': 32,
            'learning_rate': 0.001,
            'optimizer': 'Adam'
        },
        'best_metrics': {
            'precision': float(trainer.best_precision),
            'epoch': trainer.best_epoch
        },
        'test_metrics': {
            'loss': float(test_metrics['loss']),
            'precision': float(test_metrics['precision']),
            'recall': float(test_metrics['recall']),
            'f1': float(test_metrics['f1']),
            'accuracy': float(test_metrics['accuracy']),
            'auc': float(test_metrics['auc'])
        },
        'data_info': metadata,
        'device': str(device)
    }
    
    with open('training_metadata.json', 'w') as f:
        json.dump(metadata_dict, f, indent=2)
    print(f"✓ Metadata saved to training_metadata.json")
    
    # ===== FINAL SUMMARY =====
    print(f"\n{'='*70}")
    print("✨ TRAINING COMPLETE")
    print("="*70)
    print(f"\nModel Performance Summary:")
    print(f"  Best Test Precision: {test_metrics['precision']:.4f}")
    print(f"  Target Precision: 0.85")
    print(f"  Status: {'✓ TARGET ACHIEVED' if test_metrics['precision'] >= 0.85 else '⚠ TARGET NOT MET'}")
    print(f"\nSaved Files:")
    print(f"  • trained_gnn_model.pt (model weights)")
    print(f"  • training_metadata.json (config & metrics)")
    print(f"  • confusion_matrix.png (visualization)")
    print(f"  • training_history.png (training curves)")
    print(f"\nNext Steps:")
    print(f"  1. Review performance visualizations")
    print(f"  2. Deploy model for inference")
    print(f"  3. Monitor predictions in production")
    print(f"  4. Collect feedback for retraining")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
