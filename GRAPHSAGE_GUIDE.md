# GraphSAGE Heterogeneous GNN - Complete Technical Guide

## Table of Contents
1. Architecture Overview
2. Graph Propagation & Aggregation Explained
3. Rare Disease Embedding Strategy
4. Link Prediction Head
5. Code Walkthrough
6. Integration with Data Pipeline

---

## 1. Architecture Overview

### High-Level Architecture

```
INPUT LAYER
  ↓
  Project all node types to shared dimension (hidden_dim=64)
  Drug features (24D) → 64D
  Disease features (40D) → 64D  
  Symptom features (15D) → 64D
  
HIDDEN LAYERS (3x)
  ↓
  Layer 1: GraphSAGE with neighborhood aggregation
    - Drug nodes aggregate from: other drugs, diseases (via interactions)
    - Disease nodes aggregate from: drugs, symptoms
    - Symptom nodes aggregate from: diseases
  ↓
  ReLU activation + Dropout (30%)
  ↓
  Layer 2: GraphSAGE with neighborhood aggregation
  ↓
  ReLU activation + Dropout (30%)
  ↓
  Layer 3: GraphSAGE with neighborhood aggregation
  ↓
  ReLU activation + Dropout (30%)
  
LINK PREDICTION HEAD
  ↓
  For each drug-disease pair:
    1. Extract drug embedding (64D) + disease embedding (64D)
    2. Concatenate → 128D vector
    3. Pass through MLP:
       128D → 64D (ReLU) → Dropout → 32D (ReLU) → Dropout → 1D (Sigmoid)
    4. Output: Safety probability (0=unsafe, 1=safe)
```

### Node and Edge Types

**Node Types:**
- `drug`: 45 nodes, 24D features (pharmacological properties)
- `disease`: 52 nodes, 40D features (clinical characteristics)
- `symptom`: 20 nodes, 15D features (symptom presentations)

**Edge Types:**
- `(drug, interact_safe, disease)`: 40-45 edges (safe interactions)
- `(drug, interact_unsafe, disease)`: 35-40 edges (contraindications)
- `(disease, has_symptom, symptom)`: 50+ edges (clinical manifestations)

---

## 2. Graph Propagation & Aggregation Explained

### GraphSAGE Core Mechanism

GraphSAGE = **SAmple and aggreGatE** - A scalable approach to learning node embeddings.

#### Mathematical Formulation

For layer k, node v updates its embedding as:

```
STEP 1: Sample neighbors
  N_v = SAMPLE(neighbors_of_v, size=K)  # In our case, K=all (no sampling)

STEP 2: Aggregate neighbor embeddings
  h_agg = AGGREGATE({h_u^(k-1) : u ∈ N_v})
  
  Common aggregators:
  - Mean:     h_agg = (1/|N_v|) * Σ h_u
  - Max:      h_agg[i] = max({h_u[i] : u ∈ N_v})
  - LSTM:     h_agg = LSTM(h_u1, h_u2, ..., h_u|N_v|)
  - GCN:      h_agg = σ(W * Σ (h_u / √(d_u * d_v)))
  
  We use: MEAN aggregation (simple, stable, effective)

STEP 3: Update node embedding
  h_v^(k) = σ(W_self * h_v^(k-1) || W_neigh * h_agg)
  
  Where:
  - h_v^(k-1) = node v's embedding at layer k-1
  - h_agg = aggregated neighbor embeddings
  - W_self, W_neigh = learnable weight matrices
  - || = concatenation, or in our case, addition
  - σ = activation function (ReLU)
```

### Example: Single Aggregation Step

**Scenario:** Disease node `D5` (Diabetes) updating its embedding

```
NEIGHBORS OF D5 (before aggregation):
  Drug D1 embedding: [0.5, -0.2, 0.8, ...]  (64D)
  Drug D2 embedding: [0.3,  0.1, 0.6, ...]  (64D)
  Drug D3 embedding: [0.8, -0.1, 0.4, ...]  (64D)
  Symptom S1 embedding: [-0.1, 0.7, 0.2, ...] (64D)
  Symptom S2 embedding: [0.6, 0.3, -0.4, ...] (64D)

AGGREGATION (Mean):
  h_agg = (1/5) * [
    [0.5, -0.2, 0.8, ...] +
    [0.3,  0.1, 0.6, ...] +
    [0.8, -0.1, 0.4, ...] +
    [-0.1, 0.7, 0.2, ...] +
    [0.6, 0.3, -0.4, ...]
  ]
  h_agg = [0.42, 0.16, 0.44, ...]  (64D)

UPDATE:
  h_self^(k-1) = [0.4, 0.2, 0.3, ...]  (D5's current embedding)
  
  h_self_proj = W_self * h_self = [0.6, -0.1, 0.5, ...]  (64D)
  h_agg_proj = W_agg * h_agg = [0.3, 0.4, -0.2, ...]  (64D)
  
  combined = h_self_proj + h_agg_proj = [0.9, 0.3, 0.3, ...]
  h_v^(k) = ReLU(combined) = [0.9, 0.3, 0.3, ...]  ← New embedding for D5
```

### Why Aggregation Works

**Key Insight:** Each node learns to integrate information from its neighbors.

1. **Local Structure Capture**: Drugs similar to D5's neighbors likely interact similarly
2. **Multi-hop Context**: 3 layers = ~8 neighbor hops = broad context window
3. **Learnable Integration**: W matrices learn which neighbor features matter

### Heterogeneous Aggregation

In our heterogeneous graph, disease nodes receive messages from MULTIPLE node types:

```
Disease Node D5 receives:
  - Messages from drugs (via interact edges)
    h_msg_drug = W_drug * h_drug_neighbor
  
  - Messages from symptoms (via has_symptom edges)
    h_msg_symptom = W_symptom * h_symptom_neighbor
  
  - Combined and aggregated
    h_agg = MEAN(h_msg_drug_i, h_msg_symptom_j)
```

This allows the model to learn:
- Drug-disease interaction patterns
- Disease-symptom manifestation patterns
- Implicit cross-type relationships

---

## 3. Rare Disease Embedding Strategy

### The Problem

Rare diseases have few training examples:
- Standard disease: 8 interactions (drug pairs)
- Rare disease: 2-3 interactions

**Challenge:** How to learn good representations with so few examples?

### Our Solution: Multi-Part Strategy

#### Part 1: Sparse Initialization

```python
# Instead of random initialization:
embedding = torch.randn(embedding_dim)  # Dense, all dimensions active

# Use sparse init:
embedding = torch.zeros(embedding_dim)
active_indices = [2, 15, 47]  # Only 3 active dimensions
embedding[active_indices] = torch.randn(3)  # [0, 0, 0.5, ..., -0.3, ..., 0.8, ..., 0]
```

**Why?** Reduces parameter space → easier to learn with few examples

#### Part 2: Hash-Based Seeding

```python
# Deterministic initialization based on disease name
disease_name = "RARE_KIDNEY_DISEASE"
seed = hash(disease_name) % 2^31
torch.manual_seed(seed)
# Initialize this specific disease's embedding from this seed
```

**Why?** Ensures reproducibility + diseases with similar names get similar seeds

#### Part 3: Regularization Loss

```python
def regularization_loss(rare_disease_embeddings):
    """
    Prevent rare disease embeddings from collapsing to similar values
    
    Compute pairwise distances between rare disease embeddings
    If distance < threshold, add penalty
    
    This encourages: Each rare disease learns DISTINCT patterns
    """
    distances = torch.cdist(rare_disease_embeddings, rare_disease_embeddings)
    min_distance = 0.3
    penalty = max(0, min_distance - distances).mean()
    return penalty

# Total loss = prediction_loss + 0.1 * regularization_loss
```

**Why?** Without this, all rare diseases might learn identical patterns → poor generalization

#### Part 4: Training Emphasis

```python
# During training, weight rare disease samples more heavily
sample_weights = {
    'common_disease': 1.0,
    'rare_disease': 2.0  # Appears 2x in mini-batches
}
```

### Rare Disease Node Embedding Example

```
Disease: RARE_HEREDITARY_ANGIOEDEMA
Prevalence: 3 interactions (very rare)

EMBEDDING JOURNEY:
  Initialization: Sparse 32D vector with 3 active dims = [0, 0, 0.2, 0, ..., -0.5, ..., 0.8]
  
  After layer 1: 
    Aggregates from 2 drugs it interacts with
    Learns: "These 2 drugs cause similar reactions"
    New embedding: [0.1, -0.2, 0.25, ..., -0.4, ..., 0.9]
    
  After layer 2:
    Aggregates again + learns from drug features
    New embedding: [0.15, -0.15, 0.3, ..., -0.35, ..., 0.85]
    
  After layer 3:
    Final refined embedding with multi-hop context
    
  Purpose: Extrapolate from 3 known interactions to predict new ones
```

---

## 4. Link Prediction Head

### Binary Classification for Safety

```
Input: Drug-Disease pair
  Drug embedding (64D): [drug_feature_1, ..., drug_feature_64]
  Disease embedding (64D): [disease_feature_1, ..., disease_feature_64]
  
Step 1: Concatenation
  combined = [d_1, ..., d_64, disease_1, ..., disease_64]  # 128D vector
  
Step 2: MLP Classification
  layer_1 = ReLU(W1 @ combined + b1)  # 128D → 64D
  dropout_1 = Dropout(layer_1, p=0.3)
  
  layer_2 = ReLU(W2 @ dropout_1 + b2)  # 64D → 32D
  dropout_2 = Dropout(layer_2, p=0.3)
  
  output = Sigmoid(W3 @ dropout_2 + b3)  # 32D → 1D
  
Output: Probability ∈ [0, 1]
  - Close to 1: Likely SAFE interaction
  - Close to 0: Likely UNSAFE (contraindication)
```

### Training with Binary Cross-Entropy

```python
def loss(predictions, targets):
    """
    predictions: [batch_size] ∈ [0, 1]
    targets: [batch_size] ∈ {0, 1}
    
    BCE = -[targets * log(pred) + (1-targets) * log(1-pred)]
    """
    return nn.BCELoss(predictions, targets)

# Example:
# Prediction: 0.85 (95% confident it's safe)
# Target: 1 (yes, it's actually safe)
# Loss: small ✓
#
# Prediction: 0.85
# Target: 0 (actually it's unsafe!)
# Loss: large ✗ (model learns to predict lower next time)
```

---

## 5. Code Walkthrough

### Component 1: RareDiseaseEmbeddingLayer

```python
class RareDiseaseEmbeddingLayer(nn.Module):
    """Handles special initialization and regularization for rare diseases"""
    
    def __init__(self, num_diseases, embedding_dim=32):
        # Create embedding matrix: [num_diseases, embedding_dim]
        self.disease_embeddings = nn.Embedding(num_diseases, embedding_dim)
        
        # Mark which diseases are rare
        self.rare_disease_mask = torch.zeros(num_diseases, dtype=bool)
    
    def mark_rare_diseases(self, rare_indices):
        """Apply sparse initialization to rare diseases"""
        for idx in rare_indices:
            sparse_pattern = torch.zeros(embedding_dim)
            # Activate only k=3 dimensions
            active_dims = [random indices]
            sparse_pattern[active_dims] = torch.randn(3)
            self.disease_embeddings.weight[idx] = sparse_pattern
    
    def forward(self, disease_ids):
        """Get embeddings for given disease IDs"""
        return self.disease_embeddings(disease_ids)
    
    def regularization_loss(self):
        """Penalize similarity between rare disease embeddings"""
        rare_embs = self.disease_embeddings.weight[self.rare_disease_mask]
        distances = torch.cdist(rare_embs, rare_embs)
        return F.relu(0.3 - distances).mean()
```

### Component 2: SAGEAggregationLayer

```python
class SAGEAggregationLayer(nn.Module):
    """Single GraphSAGE propagation step"""
    
    def __init__(self, input_dim, output_dim, aggregation_method='mean'):
        self.weight_self = nn.Linear(input_dim, output_dim)
        self.weight_neighbor = nn.Linear(input_dim, output_dim)
    
    def aggregate(self, neighbor_embeddings):
        """Combine neighbor embeddings by averaging"""
        return neighbor_embeddings.mean(dim=1)
    
    def forward(self, self_embeddings, neighbor_embeddings):
        """
        self_embeddings: [batch, input_dim]
        neighbor_embeddings: [batch, num_neighbors, input_dim]
        """
        # Average neighbors
        agg = self.aggregate(neighbor_embeddings)
        
        # Project self and aggregated neighbors
        self_proj = self.weight_self(self_embeddings)
        neigh_proj = self.weight_neighbor(agg)
        
        # Combine
        combined = self_proj + neigh_proj
        
        # Activate
        return F.relu(combined)
```

### Component 3: HeterogeneousGraphConvolution

```python
class HeterogeneousGraphConvolution(nn.Module):
    """Handles multiple node and edge types"""
    
    def forward(self, x_dict, edge_index_dict):
        """
        x_dict: Dict[node_type] = embeddings
        edge_index_dict: Dict[edge_type] = edge lists
        """
        out_dict = {}
        
        # For each edge type, propagate messages
        for (src_type, rel, dst_type), edge_index in edge_index_dict.items():
            src_embeddings = x_dict[src_type][edge_index[0]]
            
            # Transform with edge-type-specific weights
            messages = self.edge_weights[(src_type, rel, dst_type)](src_embeddings)
            
            # Aggregate at destination
            for dst_idx in range(num_nodes[dst_type]):
                incoming = messages[edge_index[1] == dst_idx]
                out_dict[dst_type][dst_idx] = incoming.mean(dim=0)
        
        return out_dict
```

### Component 4: Complete Model Forward Pass

```python
def forward(self, x_dict, edge_index_dict, drug_disease_pairs):
    """
    Complete forward pass from input to predictions
    """
    
    # STEP 1: Project all node types
    x_dict = {
        node_type: self.input_projections[node_type](x_dict[node_type])
        for node_type in self.node_types
    }
    # Now all nodes are 64D
    
    # STEP 2: Message passing (3 layers)
    for sage_layer, dropout in zip(self.sage_layers, self.dropouts):
        # Update all nodes simultaneously
        x_dict = self._heterogeneous_propagation(sage_layer, x_dict, edge_index_dict)
        
        # Apply activation and regularization
        for node_type in x_dict:
            x_dict[node_type] = F.relu(x_dict[node_type])
            x_dict[node_type] = dropout(x_dict[node_type])
    
    # STEP 3: Extract link embeddings
    drug_embs = x_dict['drug'][drug_disease_pairs[:, 0]]  # [num_pairs, 64]
    disease_embs = x_dict['disease'][drug_disease_pairs[:, 1]]  # [num_pairs, 64]
    link_embs = torch.cat([drug_embs, disease_embs], dim=1)  # [num_pairs, 128]
    
    # STEP 4: Predict safety
    predictions = self.link_prediction_mlp(link_embs)  # [num_pairs, 1]
    
    return predictions
```

---

## 6. Integration with Data Pipeline

### Complete Workflow

```
1. DATA PREPROCESSING (data_preprocessing.py)
   ↓
   DisGeNET/DrugBank → Normalize → Build HeteroData graph
   Output: x_dict (node features), edge_index_dict (edges)

2. LOAD GNN (graphsage_heterogeneous_gnn.py)
   ↓
   model = GraphSAGEHeterogeneousGNN(input_dims, hidden_dim=64)

3. IDENTIFY RARE DISEASES
   ↓
   rare_indices = identify_rare_diseases(interactions)
   model.set_rare_diseases(num_diseases, rare_indices)

4. TRAINING
   ↓
   for epoch in range(50):
       predictions = model(x_dict, edge_index_dict, pairs)
       loss = BCE(predictions, targets) + 0.1 * rare_loss
       loss.backward()
       optimizer.step()

5. INFERENCE
   ↓
   for drug_id, disease_id in test_pairs:
       pair = torch.tensor([[drug_id, disease_id]])
       safety_score = model(..., pair)
       if safety_score > 0.5:
           print(f"Safe: {safety_score:.2%}")
```

### Example Integration Code

```python
from data_preprocessing import DataPreprocessingPipeline
from graphsage_heterogeneous_gnn import GraphSAGEHeterogeneousGNN

# 1. Get preprocessed data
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

# 2. Create model
model = GraphSAGEHeterogeneousGNN(
    input_dims={'drug': 24, 'disease': 40, 'symptom': 15},
    hidden_dim=64,
    num_layers=3
)

# 3. Setup rare diseases
rare_indices = [idx for idx, disease in enumerate(metadata['rare_diseases'])]
model.set_rare_diseases(len(metadata['disease_names']), rare_indices)

# 4. Forward pass
drug_disease_pairs = torch.tensor([[0, 5], [1, 10]])
predictions = model(x_dict, edge_index_dict, drug_disease_pairs)

print(f"Safety scores: {predictions.numpy()}")
```

---

## Key Takeaways

### Graph Propagation
- **Multi-hop context**: 3 layers = nodes learn from neighbors 3 hops away
- **Message passing**: Information flows through graph structure
- **Aggregation**: Neighbors' information combined (mean, max, or LSTM)

### Rare Disease Handling
- **Sparse init**: Only activate subset of embedding dimensions
- **Regularization**: Prevent rare embeddings from becoming similar
- **Training emphasis**: Weight rare samples higher in mini-batches

### Link Prediction
- **Concatenation**: Combine embeddings of pair
- **MLP classifier**: Learn interaction patterns
- **Sigmoid output**: Probability of safety

### Heterogeneous Graphs
- **Multiple node types**: Different feature dimensions
- **Multiple edge types**: Different semantic meanings
- **Type-specific processing**: Per-edge-type weights and aggregations

---

## References

1. **GraphSAGE Paper**: "Inductive Representation Learning on Large Graphs" (Hamilton et al., 2017)
2. **PyG Documentation**: https://pytorch-geometric.readthedocs.io/
3. **Heterogeneous GNNs**: "Heterogeneous Graph Neural Network via Attribute Completion" (Shi et al., 2021)

