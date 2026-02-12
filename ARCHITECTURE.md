"""
TECHNICAL ARCHITECTURE DOCUMENT
Graph Neural Network for Drug-Disease Interaction Prediction

This document provides detailed technical specifications of the system architecture,
data flow, and mathematical foundations.
"""

# ============================================================================
# SECTION 1: SYSTEM ARCHITECTURE OVERVIEW
# ============================================================================

"""
┌─────────────────────────────────────────────────────────────────────────┐
│                    GNN TELEMEDICINE SYSTEM                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  DATA LAYER                                                              │
│  ├─ Dataset Builder (Synthetic/Real)                                    │
│  ├─ 15 Drugs, 15 Diseases, 15 Symptoms                                  │
│  └─ 24 Interactions, 28 Associations                                    │
│         │                                                                │
│         ↓                                                                │
│  GRAPH CONSTRUCTION LAYER                                               │
│  ├─ Heterogeneous Graph (HeteroData)                                    │
│  │  ├─ Node Types: Drug, Disease, Symptom                              │
│  │  └─ Edge Types: interact_safe, interact_unsafe, has_symptom         │
│  ├─ Rare Disease Embeddings (8D per entity)                            │
│  └─ Feature Engineering                                                 │
│         │                                                                │
│         ↓                                                                │
│  MODEL LAYER                                                             │
│  ├─ GraphSAGE (3 SAGEConv layers)                                       │
│  ├─ Projection layers (drug, disease, symptom)                         │
│  ├─ Link prediction MLP head                                           │
│  └─ Output: P(safe) ∈ [0, 1]                                          │
│         │                                                                │
│         ↓                                                                │
│  TRAINING LAYER                                                         │
│  ├─ Loss: Binary Cross-Entropy                                         │
│  ├─ Optimizer: Adam (lr=0.001)                                         │
│  ├─ Metrics: Precision, Recall, F1, AUC                                │
│  └─ Target: 85%+ Precision                                             │
│         │                                                                │
│         ↓                                                                │
│  APPLICATION LAYER                                                      │
│  ├─ Clinic AI (REST API)                                               │
│  ├─ Single prediction: drug+disease→safety                            │
│  └─ Batch prediction: multiple drug options                           │
│         │                                                                │
│         ├─→ Neo4j Graph Database (persistence)                         │
│         └─→ Flask/FastAPI (telemedicine integration)                   │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
"""

# ============================================================================
# SECTION 2: DATA STRUCTURES
# ============================================================================

"""
2.1 HETEROGENEOUS GRAPH STRUCTURE

PyG HeteroData representation:

    Node Types:
    -----------
    drug (num_drugs=15):
        Features: [drug_type (one-hot), indication (one-hot)]
        Dimension: variable (depends on unique types/indications)
        Example: METFORMIN → [0, 0, 1, 0, 1, 0, 0]
                             └─── Antidiabetic ───┴─ Diabetes indication

    disease (num_diseases=15):
        Features: [category (one-hot), rare_disease_embedding (8D)]
        Dimension: num_categories + 8
        Example: KIDNEY_DISEASE → [0, 1, 0, -0.23, 0.15, ..., 0.08]
                                  └─ Renal ─┴─────── rare embedding ─────┘

    symptom (num_symptoms=15):
        Features: [symptom (one-hot)]
        Dimension: num_symptoms
        Example: FEVER → [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    Edge Types:
    -----------
    ('drug', 'interact_safe', 'disease'):
        Edges representing SAFE drug-disease interactions
        Count: ~18 edges
        Semantics: "Drug is safe for disease"

    ('drug', 'interact_unsafe', 'disease'):
        Edges representing CONTRAINDICATED interactions
        Count: ~6 edges
        Semantics: "Drug is unsafe/contraindicated for disease"

    ('disease', 'has_symptom', 'symptom'):
        Edges representing clinical manifestations
        Count: ~28 edges
        Semantics: "Disease presents with symptom"

2.2 NODE FEATURE MATRICES

    Drug feature matrix (15 × 24):
    ┌─────────────────────────────────────────────────┐
    │       Drug Type       │    Drug Indication       │
    │  [NSAID SSRI ACE ARB] │ [pain fever diab ...]    │
    ├─────────────────────────────────────────────────┤
    │ ASPIRIN:    [1 0 0 0] │ [1 1 0 0 0 ...]         │
    │ METFORMIN:  [0 0 0 0] │ [0 0 1 0 0 ...]         │
    │ LISINOPRIL: [0 0 1 0] │ [0 0 0 1 0 ...]         │
    └─────────────────────────────────────────────────┘

    Disease feature matrix (15 × (n_categories + 8)):
    ┌────────────────────────────────────────────────────────┐
    │  Category (one-hot)  │  Rare Disease Embedding (8D)   │
    ├────────────────────────────────────────────────────────┤
    │ DIABETES: [1 0 0] 0 │  [-0.12  0.45  0.08 ...]      │
    │ HYPERTENSION: [0 1] │  [ 0.23  0.01 -0.15 ...]      │ (not rare)
    │ KIDNEY_DISEASE: [0] │  [ 0.50 -0.32  0.61 ...]      │ (rare!)
    └────────────────────────────────────────────────────────┘

2.3 LINK PREDICTION FORMAT

    Training data for link prediction:
    
    Sample pairs: (drug_idx, disease_idx) → label ∈ {0, 1}
    
    Examples:
    (0, 0) → 1  (METFORMIN + DIABETES_TYPE2 = SAFE)
    (1, 1) → 1  (ASPIRIN + CHEST_PAIN = SAFE)
    (10, 9) → 0 (WARFARIN + KIDNEY_DISEASE = UNSAFE)
    (1, 12) → 0 (ASPIRIN + BLEEDING_DISORDER = UNSAFE)
"""

# ============================================================================
# SECTION 3: GNN MODEL ARCHITECTURE
# ============================================================================

"""
3.1 GRAPHSAGE CONVOLUTION OPERATION

    GraphSAGE aggregation function:
    
    h_v^(k+1) = σ(W^(k) · [h_v^(k) || AGG({h_u^(k) : u ∈ N(v)})])
    
    Where:
    - h_v^(k) = node embedding at layer k
    - N(v) = neighborhood of node v
    - AGG = aggregation function (mean, sum, LSTM)
    - σ = activation (ReLU)
    - || = concatenation
    - W^(k) = learnable weight matrix

    In PyG implementation:
    
    SAGEConv(in_channels, out_channels)
    - Samples neighborhoods (sparse sampling)
    - Applies weighted aggregation
    - Projects to output dimension

3.2 HETEROGENEOUS GRAPH CONVOLUTION

    For heterogeneous graphs, apply separate convolutions:
    
    Interaction edges (drug → disease):
    
    drug_emb' = SAGEConv(drug_emb, disease_emb,
                         edge_index=[drug_idx, disease_idx])
    
    disease_emb' = SAGEConv(disease_emb, drug_emb,
                            edge_index=[disease_idx, drug_idx])
    
    Association edges (disease → symptom):
    
    disease_emb'' = SAGEConv(disease_emb', symptom_emb,
                             edge_index=[disease_idx, symptom_idx])

3.3 LINK PREDICTION HEAD

    Input: Concatenated node embeddings for pair
    
    x = [drug_embedding || disease_embedding]  # Shape: [batch_size, 128]
    
    Feed to MLP:
    
    x → Dense(128) → ReLU → Dropout(0.3) → y1
    y1 → Dense(64) → ReLU → Dropout(0.3) → y2
    y2 → Dense(1) → Sigmoid → output ∈ [0, 1]
    
    Output interpretation:
    - output ≈ 0: Interaction is UNSAFE
    - output ≈ 1: Interaction is SAFE
    - 0 < output < 0.5: CAUTION/uncertain
    - 0.5 < output < 1: Likely SAFE

3.4 FORWARD PASS COMPUTATION

    ┌─────────────────┐
    │  Input Features │
    │ (drug, disease, │
    │   symptom)      │
    └────────┬────────┘
             │
             ├──→ Linear Projection → 64D
             │   (separate for each type)
             │
             ↓
    ┌──────────────────────────┐
    │  SAGEConv Layer 1        │
    │  Message Passing         │
    │  Drug ↔ Disease ↔ Symptom│
    └──────────┬───────────────┘
               │
               ├──→ ReLU + Dropout
               │
               ↓
    ┌──────────────────────────┐
    │  SAGEConv Layer 2        │
    │  Message Passing         │
    └──────────┬───────────────┘
               │
               ├──→ ReLU + Dropout
               │
               ↓
    ┌──────────────────────────┐
    │  SAGEConv Layer 3        │
    │  Message Passing         │
    └──────────┬───────────────┘
               │
               ├──→ ReLU + Dropout
               │
               ↓
    ┌──────────────────────────┐
    │  Extract Node Embeddings │
    │  [drug_emb || disease_emb]
    └──────────┬───────────────┘
               │
               ↓
    ┌──────────────────────────┐
    │  Dense(128) + ReLU       │
    └──────────┬───────────────┘
               │
               ↓
    ┌──────────────────────────┐
    │  Dense(64) + ReLU        │
    └──────────┬───────────────┘
               │
               ↓
    ┌──────────────────────────┐
    │  Dense(1) + Sigmoid      │
    └──────────┬───────────────┘
               │
               ↓
    ┌──────────────────────────┐
    │  Output: P(safe)         │
    │  ∈ [0, 1]              │
    └──────────────────────────┘
"""

# ============================================================================
# SECTION 4: TRAINING PROCESS
# ============================================================================

"""
4.1 LOSS FUNCTION - BINARY CROSS-ENTROPY (BCE)

    For link prediction (safety prediction):
    
    L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]
    
    Where:
    - y ∈ {0, 1}: true label (0=unsafe, 1=safe)
    - ŷ ∈ [0, 1]: predicted probability
    - log base e
    
    Interpretation:
    - When y=1 (safe): Loss = -log(ŷ)
      Minimizes when ŷ → 1
    - When y=0 (unsafe): Loss = -log(1-ŷ)
      Minimizes when ŷ → 0

4.2 OPTIMIZATION - ADAM

    Parameters:
    - Learning rate α = 0.001 (initial)
    - β₁ = 0.9 (momentum coefficient)
    - β₂ = 0.999 (adaptive learning rate coefficient)
    - Weight decay λ = 1e-5 (L2 regularization)
    
    Update rule:
    
    m_t = β₁·m_{t-1} + (1-β₁)·∇L
    v_t = β₂·v_{t-1} + (1-β₂)·(∇L)²
    
    θ_t = θ_{t-1} - α·m̂_t/(√v̂_t + ε)
    
    Where:
    - m_t = first moment estimate (momentum)
    - v_t = second moment estimate (adaptive scale)
    - θ = model parameters
    - ε = 1e-8 (numerical stability)

4.3 TRAINING LOOP

    for epoch in range(epochs):
        
        # Forward pass
        predictions = model(drug_x, disease_x, symptom_x, 
                           edge_index_dict, pairs)
        
        # Compute loss
        loss = BCE(predictions, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        clip_grad_norm_(parameters, max_norm=1.0)
        
        # Update parameters
        optimizer.step()
        
        # Evaluation
        if epoch % eval_frequency == 0:
            metrics = evaluate(model, val_pairs, val_labels)
            
        # Early stopping
        if metrics['precision'] >= target_precision:
            break
        if no_improvement > patience:
            break

4.4 METRICS COMPUTATION

    After prediction, convert probabilities to binary:
    
    ŷ_binary = 1 if ŷ ≥ 0.5 else 0
    
    Precision = TP / (TP + FP)
    - "Of all positive predictions, how many are correct?"
    
    Recall = TP / (TP + FN)
    - "Of all true positives, how many did we find?"
    
    F1 = 2 · (Precision · Recall) / (Precision + Recall)
    - Harmonic mean of precision and recall
    
    AUC-ROC = Area under the ROC curve
    - Threshold-invariant performance metric
    
    Target: Precision ≥ 0.85 (85% of safe predictions are correct)
"""

# ============================================================================
# SECTION 5: RARE DISEASE HANDLING
# ============================================================================

"""
5.1 PROBLEM STATEMENT

    Imbalanced data:
    - Common diseases: 100+ training samples
    - Rare diseases: 2-5 training samples
    
    Risk: GNN overfits to common patterns, underfits on rare diseases
    
    Solution: Specialized embeddings + training emphasis

5.2 RARE DISEASE EMBEDDINGS

    Initialization:
    
    For disease d in rare_diseases:
        e_d ~ N(μ_d, σ²)  # Normal distribution, disease-specific mean
        
    Where rare disease index determines μ (e.g., 0.5 * rare_idx)
    
    This creates learnable "anchors" in embedding space:
    
    ┌─ Feature Space ─────────────────────┐
    │                                     │
    │  Rare 1 (KIDNEY)     ×              │
    │                    /   \            │
    │     Common diseases   ×  ×          │
    │        ×  ×  ×  ×   Common          │
    │     ×        ×  ×    area          │
    │                                     │
    │  Rare 2 (LIVER)  ×                 │
    │        ×  ×  × (BLEEDING)          │
    │    × Rare area  ×                  │
    │                                     │
    └─────────────────────────────────────┘
    
    GNN learns:
    - Common disease embeddings: cluster near common patterns
    - Rare disease embeddings: learn distinctive contraindication patterns

5.3 TRAINING EMPHASIS

    Optional: Weight rare diseases higher in loss:
    
    loss_weighted = |y* loss_base
    
    Where |y* = 1 (common) or 2 (rare)
    
    Effect: Gradients during backprop emphasize rare disease pairs

5.4 SYMPTOM ASSOCIATIONS

    Rare diseases linked to distinctive symptoms:
    
    KIDNEY_DISEASE → [FATIGUE, NAUSEA]
    LIVER_DISEASE → [FATIGUE, NAUSEA]
    BLEEDING_DISORDER → [TREMOR]
    
    GNN learns through message passing:
    disease_emb combines:
    1. Category features (Renal, Hepatic, etc.)
    2. Rare embedding (learned)
    3. Symptom associations (via edges)
    
    Result: Better prediction of rare disease contraindications
"""

# ============================================================================
# SECTION 6: INFERENCE & DEPLOYMENT
# ============================================================================

"""
6.1 SINGLE PREDICTION FLOW

    Input: (drug_name, disease_name, symptoms)
    
    Step 1: Lookup indices
    drug_idx = drug_name_to_idx[drug_name]
    disease_idx = disease_name_to_idx[disease_name]
    
    Step 2: Create pair vector
    pair = torch.tensor([[drug_idx, disease_idx]])
    
    Step 3: Forward pass (batch of 1)
    with torch.no_grad():
        pred = model(drug_x, disease_x, symptom_x, edge_index_dict, pair)
    
    Step 4: Interpretation
    safety_score = pred.item()  # float in [0, 1]
    
    if safety_score >= 0.70:
        recommendation = "SAFE"
    elif safety_score >= 0.40:
        recommendation = "CAUTION"
    else:
        recommendation = "CONTRAINDICATED"
    
    Output: {safety_score, recommendation, confidence, reasoning, warnings}

6.2 BATCH PREDICTION (MULTIPLE DRUGS)

    Input: List of (drug, disease) pairs
    
    # Vectorize
    pairs_tensor = torch.tensor([(drug_idx_i, disease_idx_i) for ...])
    
    # Single model call
    with torch.no_grad():
        predictions = model(..., pairs_tensor)  # [num_pairs]
    
    # Post-process
    scores = predictions.cpu().numpy()
    recommendations = ["SAFE" if s > 0.7 else "CAUTION" if s > 0.4 else "CONTRAINDICATED" 
                      for s in scores]
    
    Advantage: Amortizes feature extraction and message passing

6.3 API SPECIFICATION

    REST Endpoint: /api/predict_safety
    
    Request (JSON):
    {
        "drug": "METFORMIN",
        "disease": "DIABETES_TYPE2",
        "symptoms": ["BLURRED_VISION", "FATIGUE"]
    }
    
    Response (JSON):
    {
        "drug": "METFORMIN",
        "disease": "DIABETES_TYPE2",
        "safety_score": 0.9234,          # [0, 1]
        "recommendation": "SAFE",         # SAFE | CAUTION | CONTRAINDICATED
        "confidence": 0.9234,             # [0, 1]
        "reasoning": "Drug METFORMIN ...",# Explanation
        "warnings": [],                   # ["Rare disease", ...]
        "timestamp": "2026-02-09T10:30:45.123456"
    }
    
    HTTP Status:
    200: Success
    400: Invalid drug/disease name
    500: Server error

6.4 CACHING STRATEGY

    For frequently accessed predictions:
    
    cache = {}  # {(drug, disease): prediction}
    TTL = 3600  # 1 hour
    
    def predict_with_cache(drug, disease):
        key = (drug, disease)
        if key in cache and cache[key]['expires'] > now():
            return cache[key]['result']
        
        result = model.predict(drug, disease)
        cache[key] = {
            'result': result,
            'expires': now() + TTL
        }
        return result
    
    Impact: 50-100x faster for repeated queries
"""

# ============================================================================
# SECTION 7: NEO4J INTEGRATION
# ============================================================================

"""
7.1 GRAPH SCHEMA

    Node Types:
    :Drug {name: string, type: string, indication: string}
    :Disease {name: string, category: string, prevalence: string, rare: boolean}
    :Symptom {name: string}
    
    Relationship Types:
    (:Drug)-[:SAFE_FOR]->(:Disease)
    (:Drug)-[:CONTRAINDICATED_FOR]->(:Disease)
    (:Disease)-[:HAS_SYMPTOM]->(:Symptom)

7.2 CYPHER QUERY EXAMPLES

    Find safe alternatives:
    MATCH (d1:Drug)-[:SAFE_FOR]->(dis:Disease {name: $disease})
    RETURN d1.name as drug, d1.type as type
    
    Check contraindications:
    MATCH (d:Drug)-[:CONTRAINDICATED_FOR]->(dis:Disease {name: $disease})
    RETURN d.name as drug, d.type as type
    
    Find diseases with symptom:
    MATCH (dis:Disease)-[:HAS_SYMPTOM]->(s:Symptom {name: $symptom})
    RETURN dis.name, dis.category
    
    Multi-hop: Find drugs causing symptom via disease:
    MATCH (d:Drug)-[:SAFE_FOR]->(:Disease)-[:HAS_SYMPTOM]->(s:Symptom {name: $symptom})
    RETURN d.name, count(*) as symptom_association
    ORDER BY symptom_association DESC

7.3 INTEGRATION WITH GNN

    GNN: Fast neural predictions for new/unseen drug-disease pairs
    Neo4j: Reliable knowledge base for known, validated interactions
    
    Hybrid approach:
    
    1. Query Neo4j for known interactions
       IF found: return cached result (high confidence)
    
    2. If unknown: use GNN prediction
       return model output
    
    3. Store high-confidence predictions back to Neo4j
       knowledge graph grows over time
"""

# ============================================================================
# SECTION 8: PERFORMANCE ANALYSIS
# ============================================================================

"""
8.1 COMPUTATION COMPLEXITY

    Model Parameters:
    - Drug projection: input_dim × 64
    - SAGEConv (3 layers): 3 × (64 × 64)
    - Disease projection: input_dim × 64
    - Symptom projection: input_dim × 64
    - MLP head: (128 × 64) + (64 × 32) + (32 × 1)
    
    Total params: ~10K-50K (depending on feature dimensions)
    Model size: <1 MB

    Forward pass (single prediction):
    - Node lookup: O(1)
    - Feature projection: O(d) per node type, d=64
    - Message passing: O(E·d) where E=average degree, d=64
    - MLP: O(hidden_dim²)
    
    Typical time: 1-5 ms per prediction (GPU), 10-50 ms (CPU)

8.2 THROUGHPUT ANALYSIS

    Single GPU (Tesla A100):
    - Batch size 32: ~2000 predictions/second
    - Batch size 128: ~5000 predictions/second
    - Memory usage: <2 GB
    
    CPU (Intel i7-13700K):
    - Batch size 1: ~100 predictions/second
    - Batch size 32: ~300 predictions/second
    
    Telemedicine clinic (1000 patients/day):
    - Predictions needed: 1000-3000
    - GPU latency budget: <1.5 seconds total
    - CPU latency budget: <30 seconds total
    Both easily satisfied.

8.3 MEMORY PROFILE

    Graph storage: 45 nodes × 64 dims + sparse edges
    ~50 KB
    
    Model weights: ~50 KB
    
    Intermediate activations: ~100 KB
    
    Total RAM per inference: <1 MB
    Total GPU VRAM: <100 MB
    
    Multiple models (e.g., 10 versions) still <1 GB
"""

# ============================================================================
# SECTION 9: FAILURE MODES & MITIGATION
# ============================================================================

"""
9.1 POTENTIAL FAILURE MODES

    1. Unknown Drug/Disease
       - Input: drug_name not in training set
       - GNN cannot predict (no node index)
       - Mitigation: Return "UNKNOWN" recommendation with confidence=0
       
    2. Low Confidence Prediction
       - GNN uncertain (safety_score near 0.5)
       - Risk: Incorrect recommendation
       - Mitigation: Flag for physician review, log for retraining
       
    3. Distribution Shift
       - New drug types not in training
       - GNN features insufficient (projected from knowledge base)
       - Mitigation: Monthly retraining on new interaction data
       
    4. Rare Disease Underfitting
       - Few samples → poor generalization
       - Solution: Specialized embeddings (implemented)
       
    5. Conflicting Information
       - Same pair marked as safe + unsafe (data error)
       - Mitigation: Rigorous data validation before training

9.2 SAFETY MEASURES

    Hard Constraints:
    - Never predict SAFE for known contraindications
    - Always flag rare diseases for specialist review
    - Log all recommendations for audit trail
    
    Soft Constraints:
    - Flag low-confidence predictions (confidence < 50%)
    - Alert on unusual patterns (e.g., all drugs unsafe)
    - Cross-check with Neo4j when available

9.3 MONITORING & ALERTING

    Track in production:
    - Prediction confidence distribution
    - Recommendation breakdown (% SAFE/CAUTION/CONTRAINDICATED)
    - Physician override rate (how often they ignore recommendation)
    - Adverse event correlation (did recommended drug cause harm?)
    
    Alerts:
    - >20% low confidence predictions: retrain
    - >10% contraindication rate: review dataset
    - Adverse events: immediate investigation
"""

# ============================================================================
# SECTION 10: SCALABILITY & FUTURE WORK
# ============================================================================

"""
10.1 SCALING TO LARGER GRAPHS

    Current: 45 nodes, 52 edges
    
    Real-world scale: 1000+ drugs, 10000+ diseases
    
    Challenges:
    1. Memory: O(n·d) for embeddings
       Solution: Sharding, mini-batch training
    
    2. Computation: Message passing becomes expensive
       Solution: Neighbor sampling (already in GraphSAGE)
    
    3. Software: Neo4j can handle 100M+ nodes/edges
       Hardware: 1 TB RAM can store ~100M nodes with embeddings
    
    Recommended architecture for scale:
    - Shard graph by disease category
    - Train separate GNN per category
    - Ensemble predictions
    - Distributed Neo4j cluster

10.2 FUTURE ENHANCEMENTS

    1. Multi-hop predictions
       "Find safe alternative drugs that cause no new symptoms"
       Implement: Path search in GNN
    
    2. Temporal aspects
       "How does drug safety change over patient's disease progression?"
       Implement: Temporal GNN (DyRep, EvolveGCN)
    
    3. Patient-specific predictions
       "Given patient demographics, is this drug safe?"
       Implement: Node features include age, comorbidities
    
    4. Adverse event prediction
       "What side effects will patient experience?"
       Implement: Multi-task learning (interaction + side effect)
    
    5. Drug combination interaction
       "Are two drugs safe together for one disease?"
       Implement: 3-way prediction (drug1 + drug2 + disease → safety)
    
    6. Explainability
       "Why did the GNN recommend this drug?"
       Implement: Attention weights, saliency maps, feature importance

10.3 RESEARCH OPPORTUNITIES

    1. Evaluating GNN architectures:
       GraphSAGE vs GAT (attention) vs GCN vs HeteroConv
    
    2. Incorporating external knowledge:
       Pre-trained drug/disease embeddings from BioBERT
    
    3. Semi-supervised learning:
       Leverage unlabeled drug-disease pairs
    
    4. Active learning:
       Which predictions to verify first to improve quickly?
    
    5. Domain adaptation:
       Adapt model trained on one healthcare system to another
"""

if __name__ == '__main__':
    print(__doc__)
    print("\nThis document provides comprehensive technical specifications.")
    print("For practical examples, see EXAMPLES.md")
    print("For configuration details, see config.py")
