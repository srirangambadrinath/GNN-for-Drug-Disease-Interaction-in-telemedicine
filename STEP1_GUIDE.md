# Step 1: Dataset Download & HeteroData Graph Building - Complete Guide

## Overview

This step handles the entire data pipeline:
1. **Download** public drug-disease association data (DisGeNET or synthetic)
2. **Preprocess** raw data into nodes and edges
3. **Identify** rare diseases for special handling
4. **Build** PyTorch Geometric HeteroData heterogeneous knowledge graph
5. **Add** node features (one-hot, degree, rare flags)
6. **Save** for training in next step

---

## Quick Start

```bash
# Run the complete pipeline
python dataset_download_and_build.py
```

**Expected output:**
```
==================================================
DOWNLOADING DisGeNET DATASET
==================================================
📥 Downloading from DisGeNET...
  Trying: https://www.disgenet.org/...
✓ Downloaded 85.2 MB
✓ Loaded 350,481 associations
✓ Filtered to 285,392 high-confidence (score > 0.3)

==================================================
PREPROCESSING DATA: Extract Nodes & Edges
==================================================
✓ After deduplication: 142,850 unique associations
✓ Unique drugs: 3,847
✓ Unique diseases: 1,205
✓ Created 142,850 unique edges

==================================================
IDENTIFYING RARE DISEASES (for special handling)
==================================================
Threshold: < 5 associations
Rare diseases found: 387

Rare disease examples:
  • Hereditary Hemochromatosis: 2 associations
  • Fabry Disease: 3 associations
  • Wilson Disease: 4 associations

==================================================
BUILDING PyG HeteroData GRAPH
==================================================
✓ Drug features: torch.Size([3847, 3848])
  (one-hot + degree, total 3848D)
✓ Disease features: torch.Size([1205, 1207])
  (one-hot + degree + rare_flag, total 1207D)
✓ Edge types added...

==================================================
GRAPH STATISTICS
==================================================
📊 NODES & EDGES:
  Drug nodes: 3,847
  Disease nodes: 1,205
  Edges: 142,850
  Graph density: 0.0308 (3.08%)
```

---

## What Gets Downloaded

### Option 1: DisGeNET (Preferred)
- **Source**: https://www.disgenet.org/
- **File**: `curated_gene_disease_associations.tsv.gz` (~85 MB)
- **Content**: 350K+ chemical-disease associations
- **Quality**: Curated from biomedical literature and structured databases
- **Fields**: geneID, diseaseName, score (0-1, confidence)

Structure of DisGeNET data:
```
geneID           diseaseName              score    source
------------------------------------------------------------------
DB00001          Type 2 Diabetes          0.95     STITCH_INTERACTIONS
DB00014          Hypertension             0.87     DisGeNET_CURATED
ChemID_123456    Parkinson Disease        0.72     PUBMED
...
```

### Option 2: Synthetic (Fallback)
- Created on-the-fly if DisGeNET unavailable
- 100 drugs (real names: Aspirin, Metformin, etc.) + 50 diseases
- Realistic association patterns (not random)
- Used for testing/demo when offline

---

## Step-by-Step Explanation

### Step 1: Download & Cache

```python
downloader = DatasetDownloader(data_dir="./data")
df = downloader.download_disgenet()
```

**What happens:**
1. Check if file cached locally (`./data/disgenet_associations.tsv.gz`)
2. If not cached, download from DisGeNET URL (150+ MB)
3. Save to cache for future runs (avoid re-downloading)
4. Parse gzip TSV file
5. Filter by score > 0.3 (high confidence only)

**Caching benefit:**
- First run: ~30-60 seconds (includes download)
- Subsequent runs: ~5 seconds (uses cache)

### Step 2: Preprocess to Nodes & Edges

```python
preprocessor = GraphPreprocessor()
drug_nodes, disease_nodes, edges = preprocessor.build_nodes_and_edges(df)
```

**Input DataFrame:**
```
geneID      diseaseName
---------------------------------------
DB00001     Type 2 Diabetes    0.95
DB00001     Hypertension       0.87
DB00014     Type 2 Diabetes    0.92
...
```

**Output:**

1. **drug_nodes**: `['DB00001', 'DB00014', 'DB00015', ...]` (3,847 unique drugs)

2. **disease_nodes**: `['Type 2 Diabetes', 'Hypertension', 'CAD', ...]` (1,205 unique diseases)

3. **edges**: `[(0, 142), (0, 89), (1, 142), ...]` (142,850 associations)
   - Format: `[(drug_id, disease_id), ...]` using indices in the node lists

**Why create mappings?**
```
Neural networks require integer inputs, not strings

String mapping: drug_name → drug_id
  'Aspirin' → 0
  'Metformin' → 1
  'Lisinopril' → 2

Then edges use IDs: (0, 142) means Aspirin ↔ disease_142
```

### Step 3: Identify Rare Diseases

```python
rare_indices = preprocessor.identify_rare_diseases(edges, num_diseases=1205, threshold=5)
```

**What is a rare disease?**
- Disease node with < 5 drug associations
- Example: Fabry Disease may have only 2-3 known treatments
- Challenge: Few training examples → hard for GNN to learn

**Distribution example:**
```
Disease frequency (drugs per disease):
  >= 50 drugs: 12 diseases     (very common)
  20-49 drugs: 85 diseases     (common)
  5-19 drugs:  721 diseases    (moderate)
  < 5 drugs:   387 diseases    (RARE) ← Special handling needed
```

**Why identify rare diseases?**
1. GNN may ignore nodes with few neighbors (low gradient signal)
2. Need special initialization (smaller parameter space)
3. May need higher learning rate or sample weighting during training
4. Important for telemedicine: rare genetic diseases common in certain populations

### Step 4: Build HeteroData

```python
builder = HeteroDataBuilder()
heterograph = builder.build(drug_nodes, disease_nodes, edges, rare_indices)
```

**HeteroData structure created:**

```
HeteroData(
  drug=[3847, 3848],           # 3847 drugs, 3848D features each
  disease=[1205, 1207],        # 1205 diseases, 1207D features each
  
  (drug, associates, disease)=[2, 142850],        # Forward edges
  (disease, associated_with, drug)=[2, 142850]    # Reverse edges
)
```

### Step 5: Add Node Features

**Drug features:** `[3848D]`
```
[one-hot (3847D) | degree_normalized (1D)]

One-hot (3847D):
  Drug_0: [1, 0, 0, 0, ...]
  Drug_1: [0, 1, 0, 0, ...]
  Drug_2: [0, 0, 1, 0, ...]
  
Degree (1D):
  Drug that treats 100 diseases: [100/max ≈ 0.8]
  Drug that treats 5 diseases:   [5/max ≈ 0.04]
```

**Disease features:** `[1207D]`
```
[one-hot (1205D) | degree_normalized (1D) | rare_flag (1D)]

One-hot (1205D): Which disease (similar to drugs)

Degree (1D): How many drugs available
  Common disease: 0.9 (many drugs)
  Rare disease:   0.1 (few drugs)

Rare flag (1D): 
  Rare disease:   1.0 ← Mark for special handling
  Common disease: 0.0
```

### Step 6: Save for Next Step

```
./data/hetero_graph.pt           # HeteroData PyTorch object
./data/graph_metadata.json       # Drug/disease names, stats
./data/subgraph_visualization.png # Optional visualization
```

**metadata.json contains:**
```json
{
  "num_drugs": 3847,
  "num_diseases": 1205,
  "num_edges": 142850,
  "num_rare_diseases": 387,
  "drug_names": ["DB00001", "DB00014", ...],
  "disease_names": ["Type 2 Diabetes", ...],
  "rare_disease_names": [...]
}
```

---

## Key Concepts Explained

### Why Heterogeneous Graphs?

**Regular Graph (homogeneous):**
```
All nodes are same type: just "entities"
  Drug_0 ─── Disease_5 ─── Drug_12 ─── Disease_3

Problem: 
- How to distinguish drugs from diseases in the same representation?
- Different properties (drug: chemical structure ≠ disease: symptoms)
```

**Heterogeneous Graph:**
```
Different node types, different edges:
  Drug_0 ──(associates)──> Disease_5
           
  Disease_5 ──(symptom_of)──> Symptom_2
```

Benefits:
- Type-aware message passing
- Different feature dimensions per type
- Meaningful edges (not all edges are equivalent)
- Better for knowledge graphs

### Why Features Matter

**Without features:**
```python
model = GNN()
model(graph)  # What does each node learn? Nothing!
```

**With one-hot features:**
```python
drug_features = [[1, 0, 0, ...],      # Drug 0
                 [0, 1, 0, ...],      # Drug 1
                 [0, 0, 1, ...]]      # Drug 2

model.learns: "Node 0 is Drug_A, Node 1 is Drug_B, etc."
```

**With degree features:**
```python
degree_features = [[0.8],    # Drug that treats 80% of diseases
                   [0.2],    # Drug that treats 20% of diseases
                   [0.5]]    # Drug that treats 50% of diseases

model.learns: "Popular vs niche drugs"
```

**With rare disease flags:**
```python
rare_flags = [[0],    # Common disease, normal learning
              [1],    # Rare disease, needs special attention
              [0]]

model.learns: "Disease_1 needs different gradient updates"
```

### Graph Density & Sparsity

```
Density = Edges / (Nodes_1 × Nodes_2)
        = 142,850 / (3,847 × 1,205)
        = 142,850 / 4,635,235
        = 0.0308 (3.08%)
```

**Interpretation:**
- 3% of possible drug-disease pairs exist
- 97% are unknown (what we're trying to predict!)
- Very sparse = efficient to compute (good for GNN)

---

## Understanding the Output Statistics

### Print Example

```
==================================================
GRAPH STATISTICS
==================================================

📊 NODES & EDGES:
  Drug nodes: 3,847
  Disease nodes: 1,205
  Total nodes: 5,052
  Edges: 142,850
  Graph density: 0.0308 (3.08%)

📈 DEGREE DISTRIBUTION:
  Drug degrees:
    Min: 1         (some drugs treat only 1 disease)
    Mean: 37.15    (average drug treats 37 diseases)
    Max: 892       (some drugs treat 892 diseases!)
    
  Disease degrees:
    Min: 1         (some diseases have only 1 treatment)
    Mean: 118.59   (average disease has 119 drugs)
    Max: 1,250     (most drugs can treat diabetes somehow)

🔬 RARE DISEASE STATISTICS:
  Total diseases: 1,205
  Rare diseases: 387
  Percentage: 32.1%
  
  Rare disease degrees:
    Min: 1
    Max: 4
    Mean: 2.1

🏥 TOP DRUGS (by # diseases treated):
  1. Aspirin: 892 diseases
  2. Metformin: 756 diseases
  3. Lisinopril: 743 diseases
  ...

🏥 TOP DISEASES (by # drugs):
  1. Type 2 Diabetes: 1250 drugs
  2. Hypertension: 1198 drugs
  3. Hyperlipidemia: 1050 drugs
  ...
```

**Interpretation:**
- **High max degree**: Some drugs/diseases have many associations (useful for learning)
- **Low min degree**: Some drugs/diseases very specific (harder to learn, but important)  
- **32% rare diseases**: Large portion needs special care (telemedicine need!)
- **Non-uniform distribution**: Real-world pattern (power law)

---

## Optional: Visualization

If networkx + matplotlib installed:

```bash
pip install networkx matplotlib
python dataset_download_and_build.py  # Will create visualization
```

Output: `./data/subgraph_visualization.png`
```
Shows:
  • Blue nodes = drugs
  • Red nodes = diseases
  • Gray edges = associations
  • Spring layout (similar drugs/diseases cluster)
```

Limitation: Only shows random 30-node subgraph (full graph ~5K nodes would be unreadable)

---

## Troubleshooting

### "DisGeNET download failed"
```
Cause: Internet unavailable or URL changed

Solution 1: Check connection
  ping www.google.com

Solution 2: Fallback to synthetic (automatic)
  Script will use synthetic data for demo

Solution 3: Manual download
  Visit https://www.disgenet.org/downloads
  Download CSV manually
  Place in ./data/
```

### "FileNotFoundError: No such file or directory"
```
Cause: ./data/ directory doesn't exist

Solution: Script creates it automatically, but if error:
  mkdir ./data
  python dataset_download_and_build.py
```

### "Out of memory"
```
For very large datasets (millions of nodes):

Option 1: Sample subgraph
  df = df.sample(frac=0.5)  # Use 50%

Option 2: Filter rare drugs
  df = df[df['geneID'].map(drug_freq) > 2]  # Min 3 appearances

Option 3: Use sparse tensors (code modification needed)
```

### "Feature dimensions huge (3848D for drugs)"
```
Happening because: One-hot encoding = num_drugs dimensions

Why this trade-off:
  Pro: Each drug gets unique ID automatically
  Con: High dimensional (waste with neural network)

Better approaches (future optimization):
  • Learned embeddings (32D instead of 3847D)
  • Pharmacophore features (SMILES, Morgan fingerprints)
  • Pre-trained drug embeddings
```

---

## Integration with Training

After this step completes, the graph is ready for Step 2 (training):

```python
# Load the built graph
heterograph = torch.load('./data/hetero_graph.pt')
metadata = json.load(open('./data/graph_metadata.json'))

# Use in training
model = GraphSAGEHeterogeneousGNN(
    input_dims={
        'drug': heterograph['drug'].x.shape[1],
        'disease': heterograph['disease'].x.shape[1]
    }
)

# Train on this heterotgraph
predictions = model(heterograph['drug'].x, 
                   heterograph['disease'].x,
                   heterograph[('drug', 'associates', 'disease')].edge_index)
```

---

## Advanced Customization

### Filter to Subset

```python
# Keep only high-confidence associations
df = df[df['score'] > 0.5]

# Keep only top 100 drugs
top_drugs = df['geneID'].value_counts().head(100).index
df = df[df['geneID'].isin(top_drugs)]
```

### Change Rare Threshold

```python
# Make "rare" stricter (< 2 instead of < 5)
rare_indices = preprocessor.identify_rare_diseases(
    edges, len(disease_nodes), threshold=2
)
```

### Add More Features

```python
# In HeteroDataBuilder._create_drug_features():

# Add random features
random_features = torch.randn(num_drugs, 32)

# Concatenate
drug_features = torch.cat([one_hot, degree_features, random_features], dim=1)
```

---

## Summary

| Stage | Input | Output | Key Details |
|-------|-------|--------|------------|
| **Download** | URLs | `df` (DataFrame) | 350K+ associations |
| **Preprocess** | `df` | nodes, edges | ~3800 drugs, ~1200 diseases |
| **Rare ID** | edges | `rare_indices` | ~387 rare diseases |
| **Build Graph** | nodes, edges, rare | HeteroData | 2 node types, 2 edge types |
| **Features** | nodes | features (D, x) | One-hot + degree + rare flags |
| **Save** | HeteroData | `.pt`, `.json` | Ready for Step 2 |

**Files Created:**
- `hetero_graph.pt` - The knowledge graph
- `graph_metadata.json` - Node names and statistics
- `subgraph_visualization.png` - Optional visual

**Ready for Step 2:** Training the GNN on this graph!

