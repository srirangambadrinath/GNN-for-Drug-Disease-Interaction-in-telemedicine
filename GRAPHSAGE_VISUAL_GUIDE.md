# GraphSAGE GNN Quick Reference - Visual Architecture Guide

## 1. Complete Model Architecture Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    INPUT NODES & FEATURES                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Drug nodes (45)             Disease nodes (52)   Symptom (20) │
│  ↓ 24-dim features           ↓ 40-dim features    ↓ 15-dim      │
│  [phar, mech, side, ...]     [severity, age, ...]  [pain, ...]  │
│                                                                 │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ↓
┌─────────────────────────────────────────────────────────────────┐
│            PROJECTION LAYER: All → 64-dimensional               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  W_drug: 24→64      W_disease: 40→64      W_symptom: 15→64     │
│  Drug: [... 64D ...]  Disease: [... 64D ...]  Symptom: [... 64D │
│                                                                 │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                 ┌─────────────┼─────────────┐
                 │ SAGE Layer 1│             │
                 │             │             │
    ┌────────────▼─────────────▼──────────────▼──────┐
    │  NEIGHBORHOOD AGGREGATION & MESSAGE PASSING    │
    │  ├─ Drug neighbors: aggregate from drugs/diseases
    │  ├─ Disease neighbors: aggregate from drugs/symptoms
    │  └─ Symptom neighbors: aggregate from diseases
    │                                                 │
    │  h_new = ReLU(W_self * h_self + W_neighbor * agg(h_neighbors))
    │                                                 │
    └────────────┬────────────┬────────────┬─────────┘
                 │            │            │
                 ↓            ↓            ↓
            Dropout(30%)  Dropout(30%)  Dropout(30%)
                 │            │            │
    ┌────────────▼─────────────▼──────────────▼──────┐
    │          SAGE Layer 2 (Same as Layer 1)        │
    │         [2nd round of message passing]         │
    └────────────┬──────────────────────────────────┘
                 │
                 ↓
    ┌────────────┴──────────────────────────────────┐
    │          SAGE Layer 3 (Same as Layer 1)       │
    │        [3rd round of message passing]         │
    │                                               │
    │  Now each node has 64D embedding with        │
    │  information aggregated from 3-hop neighbors │
    └────────────┬──────────────────────────────────┘
                 │
    ┌────────────▼──────────────────────────────────┐
    │       LINK PREDICTION HEAD                    │
    │  Extract embeddings for drug-disease pairs   │
    ├────────────────────────────────────────────┤
    │  Drug embedding (64D) ────┐                 │
    │                           ├──→ Concatenate │
    │ Disease embedding (64D) ──┤    (128D)      │
    │                                             │
    │  [drug_f1, ..., drug_f64, disease_f1, ... │
    │   ... disease_f64]                          │
    │                                             │
    └────────────┬──────────────────────────────────┘
                 │
    ┌────────────▼──────────────────────────────────┐
    │  MLP CLASSIFIER                              │
    │  128D → 64D (ReLU) → Dropout → 32D (ReLU)   │
    │         → Dropout → 1D (Sigmoid)             │
    │                                              │
    │  Output: Probability [0, 1]                  │
    │  0 = Unsafe interaction                      │
    │  1 = Safe interaction                        │
    └────────────┬──────────────────────────────────┘
                 │
                 ↓
           PREDICTION
          (per drug-disease pair)
```

---

## 2. Message Passing Mechanics (Per Layer)

```
NEIGHBORHOOD AGGREGATION EXAMPLE
═════════════════════════════════════════════════════════

Target: Disease node D5 (Diabetes Type 2)

Step 1: COLLECT NEIGHBORS
┌─────────────────────────────────────────────────┐
│ Drugs that interact with D5:                    │
│  • Metformin (D1)    → embedding [0.5, -0.2, ...]
│  • Glibenclamide (D2) → embedding [0.3, 0.1, ...]
│  • Insulin (D3)      → embedding [0.8, -0.1, ...]
│                                                  │
│ Symptoms of D5:                                 │
│  • Hyperglycemia (S1) → embedding [-0.1, 0.7, ...]
│  • Polyuria (S2)      → embedding [0.6, 0.3, ...]
│                                                  │
│ Total neighbors: 5 nodes                        │
└─────────────────────────────────────────────────┘

Step 2: AGGREGATE (Mean)
┌─────────────────────────────────────────────────┐
│ h_agg = (1/5) * Σ(h_neighbor)                  │
│       = (1/5) * [                              │
│           [0.5, -0.2, ...] +  (Metformin)      │
│           [0.3,  0.1, ...] +  (Glibenclamide)  │
│           [0.8, -0.1, ...] +  (Insulin)        │
│           [-0.1, 0.7, ...] +  (Hyperglycemia)  │
│           [0.6,  0.3, ...]    (Polyuria)       │
│         ]                                       │
│       = [0.42, 0.16, ...]  ← Average           │
└─────────────────────────────────────────────────┘

Step 3: UPDATE D5's EMBEDDING
┌─────────────────────────────────────────────────┐
│ h_D5_old = [0.4, 0.2, ...]  (current embedding)
│                                                  │
│ h_self_proj = W_self * h_D5_old                │
│             = [0.6, -0.1, ...]  (64D)          │
│                                                  │
│ h_agg_proj = W_neighbor * h_agg                │
│            = [0.3, 0.4, ...]  (64D)            │
│                                                  │
│ combined = h_self_proj + h_agg_proj            │
│          = [0.9, 0.3, ...]                     │
│                                                  │
│ h_D5_new = ReLU(combined)                      │
│          = [0.9, 0.3, ...]  ← New embedding    │
└─────────────────────────────────────────────────┘

INTERPRETATION:
• D5 learned from interactions with drugs D1, D2, D3
• D5 learned from associated symptoms S1, S2
• D5's new embedding reflects: "Diabetes interacts with these drugs
  and exhibits these symptoms"
```

---

## 3. Rare Disease Embedding Strategy

```
NORMAL DISEASE (8+ interactions)
═════════════════════════════════════════════
1. Initialize: Random dense embedding
   [0.5, 0.2, -0.3, 0.1, 0.4, -0.2, 0.8, ...]  (64 values)
   
2. Train: Aggregate from many neighbors
   Multiple interactions → rich gradient signal
   
3. Learn: Specific patterns from drugs/symptoms
   
Result: Well-learned, stable representation


RARE DISEASE (2-3 interactions)  ← CHALLENGE
═════════════════════════════════════════════════════════════

Problem: Few training examples
│
├─ Vanishing gradients (rare nodes get low gradient signals)
├─ Overfitting (can't generalize from 2 samples)
└─ Collapse (might become similar to other rare diseases)

Solution: Multi-Part Strategy
│
├─ PART 1: SPARSE INITIALIZATION
│  │
│  ├─ Normal:     [a, b, c, d, e, f, ...]  (64 active)
│  └─ Sparse:     [0, 0, c, 0, e, 0, ...]  (only k=3-4 active)
│     └─ Why: Reduce parameter space
│        Easier to learn with few samples
│
├─ PART 2: HASH-BASED SEEDING
│  │
│  disease_name = "RARE_KIDNEY_DISEASE"
│  seed = hash(disease_name) % 2^31
│  torch.manual_seed(seed)
│  └─ Why: Reproducible across runs
│     Similar disease names get similar patterns
│
├─ PART 3: REGULARIZATION LOSS
│  │
│  rare_embeddings = [emb_kidney, emb_liver, emb_bleeding, ...]
│  distances = pairwise_distances(rare_embeddings)
│  └─ If any pair too similar:
│     loss += penalty
│  └─ Why: Each rare disease learns DISTINCT patterns
│     Prevents collapse to same embedding
│
└─ PART 4: TRAINING EMPHASIS
   │
   ├─ Sample rare diseases 2x more in mini-batches
   └─ Why: Higher gradient signal for rare nodes

RESULT:
At inference: Rare diseases extrapolate from few examples
via learned patterns + multi-hop neighbor context
```

---

## 4. Link Prediction: How Safety Predictions Work

```
EXAMPLE PREDICTION SCENARIO
═════════════════════════════════════════════

Drug: Warfarin (blood thinner)
Disease: Atrial Fibrillation (AFib)

Question: Is this combination SAFE?

Step 1: Get final embeddings (after 3 SAGE layers)
┌──────────────────────────────────────────┐
│ Warfarin embedding (64D):                │
│ [0.7, -0.3, 0.5, ..., learned features] │
│ Captures: anticoagulant properties,      │
│           interactions with foods/drugs, │
│           bleeding risks, etc.           │
│                                          │
│ AFib embedding (64D):                    │
│ [0.4, 0.8, -0.2, ..., learned features] │
│ Captures: cardiac condition severity,    │
│           comorbidities, patient age,    │
│           stroke risk, etc.              │
└──────────────────────────────────────────┘

Step 2: Concatenate
┌──────────────────────────────────────────┐
│ Combined: [0.7, -0.3, 0.5, ..., 64 dims │
│           0.4, 0.8, -0.2, ..., 64 dims] │
│                                          │
│ Size: 128D vector capturing both         │
│ drug properties AND disease context      │
└──────────────────────────────────────────┘

Step 3: MLP Prediction
┌──────────────────────────────────────────────────┐
│ INPUT (128D)                                     │
│         ↓                                        │
│ DENSE: 128→64D  W1 @ x + b1                      │
│         ↓                                        │
│ RELU: max(0, x)  (non-linearity)                │
│         ↓                                        │
│ DROPOUT: ~randomly zero 30% of activations     │
│         ↓                                        │
│ DENSE: 64→32D  W2 @ x + b2                      │
│         ↓                                        │
│ RELU: max(0, x)                                 │
│         ↓                                        │
│ DROPOUT: ~randomly zero 30% of activations     │
│         ↓                                        │
│ DENSE: 32→1D  W3 @ x + b3  (final logit)       │
│         ↓                                        │
│ SIGMOID: 1/(1+e^-x)  converts to [0, 1]        │
│         ↓                                        │
│ OUTPUT (scalar ∈ [0, 1])                        │
└──────────────────────────────────────────────────┘

Step 4: Interpret
┌────────────────────────────────────────────┐
│ Model outputs: 0.92                        │
│                                            │
│ Interpretation:                            │
│ 92% confidence this is a SAFE interaction │
│                                            │
│ Decision:                                  │
│ probability > 0.5 ⟹ SAFE ✓                │
│ probability < 0.5 ⟹ UNSAFE ✗              │
└────────────────────────────────────────────┘

Medical interpretation:
✓ Model learned: Warfarin + AFib is common safe combo
  (Warfarin is standard for AFib stroke prevention)
```

---

## 5. Training Process

```
ALGORITHM: Training the GraphSAGE GNN
═════════════════════════════════════════════════════════════════

INPUT: 
  - Heterogeneous graph (drugs, diseases, symptoms, edges)
  - Set of drug-disease pairs with labels (safe=1, unsafe=0)
  - Hyperparameters: learning_rate=0.001, epochs=50, batch_size=32

LOOP (for each epoch):
  │
  ├─ Shuffle training pairs
  │
  └─ FOR EACH BATCH OF PAIRS:
     │
     ├─ Forward Pass:
     │  ├─ Project all nodes to 64D
     │  ├─ Apply SAGE Layer 1: aggregate neighbors, ReLU
     │  ├─ Apply SAGE Layer 2: aggregate neighbors, ReLU
     │  ├─ Apply SAGE Layer 3: aggregate neighbors, ReLU
     │  └─ Predict safety: concatenate pair embeds → MLP → sigmoid
     │     predictions: [batch_size] ∈ [0, 1]
     │
     ├─ Compute Loss:
     │  ├─ Link Prediction Loss:
     │  │  loss_link = BCE(predictions, targets)
     │  │  BCE = -[target*log(pred) + (1-target)*log(1-pred)]
     │  │
     │  ├─ Rare Disease Loss (optional):
     │  │  loss_rare = regularization(rare_disease_embeddings)
     │  │  Penalizes similar rare embeddings
     │  │
     │  └─ Total Loss:
     │     loss_total = loss_link + 0.1 * loss_rare
     │
     ├─ Backward Pass:
     │  loss_total.backward()
     │  Compute gradients for all parameters
     │  ∂loss/∂W_self, ∂loss/∂W_neighbor, etc.
     │
     ├─ Optimizer Step:
     │  W_self := W_self - learning_rate * ∂loss/∂W_self
     │  W_neighbor := W_neighbor - learning_rate * ∂loss/∂W_neighbor
     │  (All weights updated)
     │
     └─ Evaluation (every N batches):
        accuracy = (predictions > 0.5) == targets
        precision = TP / (TP + FP)
        → If precision > 0.85: EARLY STOP ✓

OUTPUT: Trained model with learned weights
        Ready for inference / deployment
```

---

## 6. Heterogeneous Edge Processing

```
EDGE TYPES IN DRUG-DISEASE GRAPH
═════════════════════════════════════════════════════════════════

┌───────────────────────────────────────────────────────────┐
│ Edge Type 1: (drug, interact_safe, disease)              │
│ Meaning: Drug is SAFE for disease                        │
│ Example: Metformin → Type 2 Diabetes                     │
│ Count: ~40 edges                                         │
│ Training label: 1 (positive)                             │
└───────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────┐
│ Edge Type 2: (drug, interact_unsafe, disease)            │
│ Meaning: Drug is CONTRAINDICATED for disease             │
│ Example: ACE-Inhibitor → Hyperkalemia                    │
│ Count: ~35 edges                                         │
│ Training label: 0 (negative)                             │
└───────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────┐
│ Edge Type 3: (disease, has_symptom, symptom)             │
│ Meaning: Disease manifests with symptom                  │
│ Example: Diabetes → Polyuria                             │
│ Count: ~50 edges                                         │
│ Purpose: Enriches disease representations                │
└───────────────────────────────────────────────────────────┘

MESSAGE PASSING BY EDGE TYPE:
═════════════════════════════════════════════════════════════════

Drug nodes aggregate from:
  ├─ Other drugs (via implicit similarity)
  └─ Diseases (via interact_safe & interact_unsafe edges)
     └─ Learns: "Which diseases use me safely?"

Disease nodes aggregate from:
  ├─ Drugs (via interact_safe & interact_unsafe edges)
  │  └─ Learns: "Which drugs work for me? Which are contraindicated?"
  └─ Symptoms (via has_symptom edges)
     └─ Learns: "What are my manifestations?"

Symptom nodes aggregate from:
  └─ Diseases (via has_symptom edges)
     └─ Learns: "Which diseases show me?"
```

---

## 7. Key Hyperparameters & Their Effects

```
PARAMETER: hidden_dim=64
─────────────────────────────────────────────────────────────
Effect: Dimension of node embeddings after each layer
├─ Smaller (32): Faster, less memory, but limited capacity
├─ Medium (64): Good balance ← RECOMMENDED
└─ Larger (128): More expressive, but slower, more memory

PARAMETER: num_layers=3
─────────────────────────────────────────────────────────────
Effect: Number of SAGE layers (hops in neighborhood)
├─ 1 layer: Only 1-hop neighbors (limited context)
├─ 2 layers: 2-hop neighbors (moderate context)
├─ 3 layers: ~3-hop neighbors (good context) ← RECOMMENDED
└─ 4+ layers: Over-smoothing risk (nodes become too similar)

PARAMETER: dropout=0.3
─────────────────────────────────────────────────────────────
Effect: Probability of zeroing activations
├─ 0.0: No regularization (prone to overfitting)
├─ 0.3: Good balance ← RECOMMENDED
└─ 0.5+: Strong regularization (may underfit)

PARAMETER: aggregation_method='mean'
─────────────────────────────────────────────────────────────
Effect: How to combine neighbor embeddings
├─ 'mean': Average (robust, stable) ← RECOMMENDED
├─ 'max': Max pooling (captures extremes)
└─ 'sum': Summation (sensitive to neighborhood size)
```

---

## 8. Common Failure Modes & Fixes

```
ISSUE: Model predicts all safe (always ~1.0)
────────────────────────────────────────────
Cause: Class imbalance (more safe than unsafe edges)
Fixes:
  ├─ Reweight loss: loss_unsafe *= 2.0
  ├─ Use focal loss: increases weight for hard negatives
  └─ Better negative sampling: ensure negatives in batches
  
ISSUE: NaN loss during training
────────────────────────────────
Cause: Learning rate too high
Fixes:
  ├─ Reduce learning_rate: 0.001 → 0.0001
  └─ Implement gradient clipping: torch.nn.utils.clip_grad_norm_

ISSUE: Rare disease predictions still poor
────────────────────────────────────────────
Cause: Rare embeddings still collapsing
Fixes:
  ├─ Increase regularization weight: 0.1 → 0.5
  ├─ Use higher learning rate for rare nodes: 2x
  └─ Pre-train on synthetic data first

ISSUE: GPU memory exceeded
──────────────────────────
Cause: Batch size too large
Fixes:
  ├─ Reduce batch_size: 32 → 16
  └─ Enable gradient checkpointing (PyTorch feature)
```

---

## 9. Quick Copy-Paste Usage

```python
from graphsage_heterogeneous_gnn import GraphSAGEHeterogeneousGNN
import torch

# Initialize
model = GraphSAGEHeterogeneousGNN(
    input_dims={'drug': 24, 'disease': 40, 'symptom': 15},
    hidden_dim=64,
    num_layers=3,
    dropout=0.3
)

# Set rare diseases
rare_indices = [5, 8, 12]  # Example
model.set_rare_diseases(num_diseases=52, rare_indices=rare_indices)

# Prepare data
x_dict = {
    'drug': torch.randn(45, 24),
    'disease': torch.randn(52, 40),
    'symptom': torch.randn(20, 15)
}

edge_index_dict = {
    ('drug', 'interact_safe', 'disease'): torch.randint(0, 45, (2, 40)),
    # ... more edge types
}

drug_disease_pairs = torch.tensor([[0, 5], [1, 10]])

# Forward pass
predictions = model(x_dict, edge_index_dict, drug_disease_pairs)
# predictions: tensor([0.92, 0.45])  → Safety scores
```

