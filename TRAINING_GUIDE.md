# GNN Training Guide - Complete Documentation

## Table of Contents
1. Quick Start
2. Training Loop Explained
3. Loss Function & Metrics
4. Interpreting Results
5. Troubleshooting
6. Model Deployment

---

## 1. Quick Start

### Run Training in 30 Seconds

```bash
# Ensure data is preprocessed
python data_preprocessing.py

# Train the model
python train_gnn.py
```

This will:
1. Load preprocessed data (~10 seconds)
2. Train for up to 50 epochs (~5 minutes on CPU, ~1 minute on GPU)
3. Generate visualizations
4. Save trained model

### Expected Output

```
======================================================================
GNN TRAINING PIPELINE
======================================================================

Device: cuda

======================================================================
STEP 1: LOADING PREPROCESSED DATA
======================================================================
✓ Loaded preprocessed graph
  Drugs: 45
  Diseases: 52
  Symptoms: 20
  Interactions: 80
  Rare diseases: 5

STEP 2: CREATING TRAINING PAIRS AND LABELS
======================================================================
✓ Created training pairs:
  Safe interactions: 40
  Unsafe interactions: 40
  Total: 80

STEP 3: TRAIN/TEST SPLIT (80/20)
======================================================================
✓ Data split:
  Train: 64 pairs (80.0%)
    Safe: 32
    Unsafe: 32
  Test: 16 pairs (20.0%)
    Safe: 8
    Unsafe: 8

[... training loops with epoch progress ...]

Epoch  50 ✓
  Train Loss: 0.2145
  Val Loss:   0.2891
  Precision:  0.8750 (best: 0.8750)
  Recall:     0.8571
  F1 Score:   0.8659
  Accuracy:   0.8750
  AUC:        0.9286

✨ TRAINING COMPLETE
======================================================================
```

---

## 2. Training Loop Explained

### High-Level Overview

```
EPOCH 1:
  ├─ TRAINING PHASE
  │  ├─ Load batch of 32 drug-disease pairs
  │  ├─ Forward pass: model(x_dict, edges, pairs) → predictions
  │  ├─ Compute loss: BCE(predictions, labels)
  │  ├─ Backward pass: loss.backward() → gradients
  │  └─ Update weights: optimizer.step()
  │
  ├─ VALIDATION PHASE
  │  ├─ Evaluate on all test pairs (no gradients)
  │  ├─ Compute metrics (precision, recall, F1, AUC)
  │  └─ Check early stopping criteria
  │
  └─ SAVE CHECKPOINT
     └─ If new best precision, save model_best.pt

EPOCH 2-50: Repeat above
```

### Data Flow During Training

```
INPUT DATA
│
├─ HeteroData graph
│  ├─ 45 drug nodes (24D features each)
│  ├─ 52 disease nodes (40D features each)
│  ├─ 20 symptom nodes (15D features each)
│  └─ Edges: drug-disease, disease-symptom
│
├─ Pairs: [drug_id, disease_id] (one pair = one batch sample)
│
└─ Labels: [0 or 1] (0=unsafe, 1=safe)

TRAINING BATCH (32 pairs)
│
├─ Forward Pass:
│  └─ GraphSAGE Model
│     ├─ Project nodes: 24D/40D/15D → 64D
│     ├─ Layer 1 SAGE: Aggregate neighbors → 64D
│     ├─ Dropout(30%)
│     ├─ Layer 2 SAGE: Aggregate neighbors → 64D
│     ├─ Dropout(30%)
│     ├─ Layer 3 SAGE: Aggregate neighbors → 64D
│     └─ Link prediction MLP:
│        └─ Concatenate drug+disease embeddings (128D)
│        └─ MLP: 128→64→32→1 (Sigmoid)
│        └─ Predictions: [0.92, 0.15, 0.87, ...] (32 values)
│
├─ Loss Computation:
│  └─ BCE = -Σ[y*log(p) + (1-y)*log(1-p)]
│     └─ Value: 0.325 (example)
│
├─ Backward Pass:
│  └─ Compute gradients: ∂loss/∂W for all W
│
└─ Optimizer Step:
   └─ Update weights: W := W - lr * ∂loss/∂W
```

### Key Parameters During Training

```python
learning_rate = 0.001  # How far to move in gradient direction
                       # Too high: training oscillates
                       # Too low: training very slow

batch_size = 32        # Samples per gradient update
                       # Larger: faster, less noisy
                       # Smaller: slower, noisier gradients

dropout = 0.3          # Probability of zeroing activations
                       # Prevents overfitting
                       # Only active during training (not eval)

patience = 10          # Early stopping patience
                       # If no improvement for 10 epochs, stop
                       # Prevents wasting time on plateau
```

---

## 3. Loss Function & Metrics

### Binary Cross-Entropy (BCE) Loss

#### What It Does

```
BCE = -[y*log(p) + (1-y)*log(1-p)]

Where:
  y = true label (0 or 1)
  p = predicted probability (0 to 1)
```

#### Examples

```
Case 1: Safe interaction (y=1), predicted 0.92
  loss = -[1*log(0.92) + (1-1)*log(1-0.92)]
       = -[log(0.92) + 0]
       = -(-0.083)
       = 0.083  ← Small loss (good)

Case 2: Safe interaction (y=1), predicted 0.15
  loss = -[1*log(0.15) + 0]
       = -log(0.15)
       = 1.897  ← Large loss (bad, needs correction)

Case 3: Unsafe interaction (y=0), predicted 0.15
  loss = -[0 + 1*log(1-0.15)]
       = -log(0.85)
       = 0.163  ← Small loss (good)

Case 4: Unsafe interaction (y=0), predicted 0.92
  loss = -[0 + 1*log(0.08)]
       = -log(0.08)
       = 2.526  ← Large loss (bad, needs correction)
```

### Performance Metrics

#### 1. Precision (Most Important for Safety)

```
Precision = TP / (TP + FP)
          = True Positives / All Positive Predictions

TEACHING POINT: Why precision matters
  - We predict "safe" → is it actually safe?
  - High precision = reliable safety predictions
  - Low precision = many false alarms
  
  Example:
  - Model predicts 10 drugs are safe
  - 8 actually are safe (TP=8)
  - 2 are actually unsafe (FP=2)
  - Precision = 8/(8+2) = 0.80
  
  Interpretation: 80% of predicted-safe drugs are truly safe
  10% are falsely predicted safe (contraindications!)
```

#### 2. Recall (Don't Miss Effective Treatments)

```
Recall = TP / (TP + FN)
       = True Positives / All Actual Positives

TEACHING POINT: Why recall matters
  - Of all actually safe drugs, did we find them?
  - High recall = catch all safe treatments
  - Low recall = miss effective drugs
  
  Example:
  - There are 10 truly safe drugs for diabetes
  - Model predicts 8 as safe (TP=8)
  - Model misses 2 safe drugs (FN=2)
  - Recall = 8/(8+2) = 0.80
  
  Interpretation: We find 80% of safe drugs
  Patient misses 20% of effective treatments!
```

#### 3. F1 Score (Balance Precision & Recall)

```
F1 = 2 * (Precision * Recall) / (Precision + Recall)

TEACHING POINT: When to use F1
  - Balances both metrics equally
  - Penalizes models that are good at only one metric
  
  Example:
  Precision = 0.9, Recall = 0.5
  F1 = 2 * (0.9 * 0.5) / (0.9 + 0.5)
     = 2 * 0.45 / 1.4
     = 0.643
  
  Without F1, might think precision=0.9 is good
  But recall=0.5 means missing half of safe drugs
```

#### 4. Accuracy (Overall Correctness)

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)

TEACHING POINT: Limitations of accuracy
  - Can be misleading with imbalanced data
  - If 90% of data is "safe", always predicting "safe" = 90% accuracy!
  - But misses all the unsafe interactions
  
  Better: Use precision/recall/F1 instead
```

#### 5. AUC (Area Under ROC Curve)

```
AUC = Probability model ranks positive sample higher than negative

TEACHING POINT: Why AUC
  - Threshold-independent (doesn't use 0.5 cutoff)
  - Evaluates ranking ability
  - 1.0 = perfect, 0.5 = random, 0.0 = worst
  
  Useful for: Comparing models at different thresholds
```

---

## 4. Interpreting Results

### Training History Visualization

The script generates `training_history.png` with 4 subplots:

#### Subplot 1: Loss Curves
```
Loss
  ↑
  │     Training Loss ─── Validation Loss
  │    /                   /
  │   /                   /
  │  /___________________/
  │
  └────────────────────────→ Epoch

Good signs:
  ✓ Both curves decrease
  ✓ Validation loss ≥ training loss (expected)
  ✓ Loss plateaus at low value

Bad signs:
  ✗ Validation loss increases while training decreases (overfitting)
  ✗ Both losses plateau at high value (underfitting)
  ✗ Noisy/oscillating loss (learning rate too high)
```

#### Subplot 2: Precision/Recall/F1
```
Score
  1.0 ┤
      │         ╭─── Precision
  0.85 ┼─ ─ ─ ─╦─ ─ ─ ─ Target
      │        ╱
  0.8 ┤      ╱  ╱─── Recall
      │    ╱ ╱
  0.7 ┤  ╱ ╱
      │╱ ╱
      └────────────→ Epoch

Interpretation:
  - Precision > Recall: Being conservative (fewer false positives)
  - Recall > Precision: Being aggressive (finding more true positives)
  - F1 in middle: Good balance
```

#### Subplot 3: Accuracy/AUC
```
Both should increase over epochs
Both should be > 0.80 for good model
AUC typically higher than accuracy (more informative)
```

#### Subplot 4: Summary Statistics
```
Shows final metrics in text format
Quick reference for overall performance
```

### Confusion Matrix

Output format:
```
                PREDICTED
            Unsafe    Safe
ACTUAL  
Unsafe    [TN=8     FP=1]
Safe      [FN=2     TP=12]
```

Interpretation:
```
TN=8:  Model correctly identified 8 unsafe drugs
FP=1:  Model incorrectly predicted 1 unsafe drug as safe (DANGEROUS!)
FN=2:  Model missed 2 safe drugs
TP=12: Model correctly identified 12 safe drugs

Observations:
  • Few false positives (good - safety critical)
  • Some false negatives (acceptable - patient has other options)
```

---

## 5. Troubleshooting

### Issue 1: NaN Loss

```
Error: loss=NaN during training

Cause: Exploding gradients
  • Learning rate too high
  • Gradients grow exponentially

Solution:
  • Reduce learning_rate: 0.001 → 0.0001
  • Enable gradient clipping (already done in code)
  • Check input data for outliers

Code in train_gnn.py:
  torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
```

### Issue 2: Loss Plateaus High

```
Loss stuck at ~0.5-0.7, not improving

Cause: Model cannot learn
  • Learning rate too low
  • Model architecture too simple
  • Data too noisy

Solutions:
  • Increase learning_rate: 0.001 → 0.01
  • Increase hidden_dim: 64 → 128
  • Increase num_layers: 3 → 4
  • Check data quality
```

### Issue 3: Precision Stuck Below 85%

```
Precision = 0.75, cannot reach target 0.85

Possible causes:
  1. Class imbalance (more unsafe than safe)
  2. Features not discriminative
  3. Model underfitting

Solutions:
  1. Balance data: Oversample safe, undersample unsafe
  2. Add hand-crafted features
  3. Increase complexity: hidden_dim, num_layers
  4. Train longer: increase patience or max epochs

Debug code:
  safe_count = (all_labels == 1).sum()
  unsafe_count = (all_labels == 0).sum()
  print(f"Safe: {safe_count}, Unsafe: {unsafe_count}")
  print(f"Ratio: {safe_count / unsafe_count:.2f}")
```

### Issue 4: Overfitting (Gap Between Train & Val Loss)

```
Train Loss = 0.15, Val Loss = 0.45

Cause: Model memorizing training set

Solutions:
  1. Increase dropout: 0.3 → 0.5
  2. Reduce model size: hidden_dim 64 → 32
  3. Add L2 regularization
  4. Use more data
  5. Early stopping (already implemented)

Code to add:
  # L2 regularization
  l2_lambda = 0.0001
  l2_loss = l2_lambda * sum(p.pow(2).sum() for p in model.parameters())
  total_loss = bce_loss + l2_loss
```

### Issue 5: Fast Overfitting / Divergence

```
Epoch 1: Good metrics
Epoch 2: Suddenly crashes or diverges

Cause: Learning rate too high or bad initialization

Solutions:
  • Reduce learning_rate by 10x
  • Use learning rate scheduling
  • Check for outliers in features

Code for learning rate scheduling:
  scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
  # After each epoch:
  scheduler.step()
```

---

## 6. Model Deployment

### Save & Load Trained Model

```python
# SAVE
trainer.save_checkpoint('trained_gnn_model.pt')

# LOAD
trainer.load_checkpoint('trained_gnn_model.pt')
model = trainer.model

# Or directly:
checkpoint = torch.load('trained_gnn_model.pt')
model.load_state_dict(checkpoint['model_state'])
```

### Make Predictions on New Data

```python
from graphsage_heterogeneous_gnn import GraphSAGEHeterogeneousGNN
from data_preprocessing import load_hetero_graph

# Load model and data
checkpoint = torch.load('trained_gnn_model.pt')
model = GraphSAGEHeterogeneousGNN(...)
model.load_state_dict(checkpoint['model_state'])
model.eval()

# Get data
heterograph, metadata = load_hetero_graph()
x_dict = {...}
edge_index_dict = {...}

# Predict for drug-disease pairs
drug_disease_pairs = torch.tensor([
    [0, 5],    # Drug 0, Disease 5
    [1, 10],   # Drug 1, Disease 10
])

with torch.no_grad():
    predictions = model(x_dict, edge_index_dict, drug_disease_pairs)
    
# predictions: tensor([0.92, 0.45])
# Interpretation:
#   Drug 0 + Disease 5: 92% safe
#   Drug 1 + Disease 10: 45% safe (borderline, caution)
```

### REST API Deployment

```python
from flask import Flask, request, jsonify
import torch

app = Flask(__name__)
model = None

@app.route('/predict', methods=['POST'])
def predict():
    """
    POST /predict
    Body: {"drug_id": 0, "disease_id": 5}
    Response: {"safety_score": 0.92, "recommendation": "SAFE"}
    """
    data = request.json
    drug_id = data['drug_id']
    disease_id = data['disease_id']
    
    pair = torch.tensor([[drug_id, disease_id]])
    
    with torch.no_grad():
        score = model(x_dict, edge_index_dict, pair)[0].item()
    
    recommendation = "SAFE" if score > 0.5 else "UNSAFE"
    
    return jsonify({
        "drug_id": drug_id,
        "disease_id": disease_id,
        "safety_score": score,
        "confidence": max(score, 1-score),
        "recommendation": recommendation
    })

if __name__ == '__main__':
    # Load model
    checkpoint = torch.load('trained_gnn_model.pt')
    model = GraphSAGEHeterogeneousGNN(...)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    
    app.run(host='0.0.0.0', port=5000)
```

### Batch Prediction

```python
# For many drug-disease pairs
test_pairs = [
    [0, 5], [1, 10], [2, 15], [3, 20], ...
]

pairs_tensor = torch.tensor(test_pairs)

with torch.no_grad():
    all_predictions = model(x_dict, edge_index_dict, pairs_tensor)

for i, (drug_id, disease_id) in enumerate(test_pairs):
    score = all_predictions[i].item()
    print(f"Drug {drug_id} + Disease {disease_id}: {score:.2%}")
```

---

## 7. Advanced Topics

### Hyperparameter Tuning

```python
# Grid search
configs = [
    {'hidden_dim': 32, 'num_layers': 2, 'dropout': 0.2},
    {'hidden_dim': 64, 'num_layers': 3, 'dropout': 0.3},
    {'hidden_dim': 128, 'num_layers': 4, 'dropout': 0.4},
]

best_model = None
best_precision = 0

for config in configs:
    model = GraphSAGEHeterogeneousGNN(**config)
    trainer = GNNTrainer(model)
    trainer.train(train_loader, test_loader)
    
    if trainer.best_precision > best_precision:
        best_precision = trainer.best_precision
        best_model = model
        best_config = config

print(f"Best config: {best_config}")
print(f"Best precision: {best_precision}")
```

### Handling Class Imbalance

If more unsafe than safe interactions:

```python
# Option 1: Weighted loss
pos_weight = (num_unsafe / num_safe)  # e.g., 2.0
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# Option 2: Rebalance batches
from sklearn.utils.class_weight import compute_class_weight
weights = compute_class_weight('balanced', classes=np.array([0,1]), y=all_labels)

# Option 3: Resampling
from imblearn.over_sampling import RandomOverSampler
ros = RandomOverSampler()
X_resampled, y_resampled = ros.fit_resample(all_pairs, all_labels)
```

### Fine-Tuning from Pretrained Model

```python
# Load pretrained
checkpoint = torch.load('trained_gnn_model.pt')
model.load_state_dict(checkpoint['model_state'])

# Train with lower learning rate
optimizer = Adam(model.parameters(), lr=0.0001)
trainer = GNNTrainer(model, learning_rate=0.0001)

# Freeze early layers (optional)
for layer in model.sage_layers[:2]:
    for param in layer.parameters():
        param.requires_grad = False
```

---

## Summary

| Metric | Meaning | Target |
|--------|---------|--------|
| Precision | % of predicted-safe that are truly safe | > 85% |
| Recall | % of actually-safe that we find | > 75% |
| F1 | Harmonic mean | > 0.80 |
| Accuracy | Overall correctness | > 80% |
| AUC | Ranking ability | > 0.90 |

The training script implements best practices:
- Early stopping to prevent overfitting
- Gradient clipping to prevent explosion
- Separate train/validation metrics
- Clear progress reporting
- Confusion matrix visualization
- Metric tracking over epochs

Key files generated:
- `trained_gnn_model.pt` - Trained model weights
- `training_metadata.json` - Config and results
- `confusion_matrix.png` - Classification breakdown
- `training_history.png` - Learning curves

