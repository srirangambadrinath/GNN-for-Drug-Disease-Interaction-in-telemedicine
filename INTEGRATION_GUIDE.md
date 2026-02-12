"""
INTEGRATION GUIDE: Data Preprocessing + GNN Training Pipeline
Complete workflow from dataset download to model predictions
"""

# ============================================================================
# EXAMPLE 1: Download & Preprocess Real Data, Then Train GNN
# ============================================================================

"""
This example shows the complete workflow:
1. Download data from DisGeNET, DrugBank, OpenFDA
2. Preprocess and build heterogeneous graph
3. Train GNN on the preprocessed data
4. Make predictions with Clinic AI

STEP-BY-STEP EXECUTION:
"""

print("""
COMPLETE WORKFLOW: Data → Graph → Training → Prediction
=========================================================

# STEP 1: Preprocess data
from data_preprocessing import DataPreprocessingPipeline

pipeline = DataPreprocessingPipeline(data_dir="./data")
heterograph, metadata = pipeline.run()

Expected output:
✓ Downloaded ~100 gene-disease associations
✓ Downloaded drugs from DrugBank
✓ Identified rare diseases (KIDNEY_DISEASE, LIVER_DISEASE, etc.)
✓ Built heterogeneous graph (45+ nodes, 50+ edges)
✓ Graph saved to ./data/hetero_graph.pt

# STEP 2: Train GNN on preprocessed data
from gnn_drug_disease_prediction import *

# Initialize model
input_dims = {
    'drug': heterograph['drug'].x.shape[1],
    'disease': heterograph['disease'].x.shape[1],
    'symptom': heterograph['symptom'].x.shape[1]
}

model = DrugDiseaseInteractionGNN(
    input_dims=input_dims,
    hidden_dim=64,
    num_layers=3,
    dropout=0.3
)

# Build link prediction dataset
from gnn_drug_disease_prediction import HeterogeneousGraphBuilder
graph_builder = HeterogeneousGraphBuilder(dataset_builder=None)
graph_builder.heterograph = heterograph

all_edges, all_labels = graph_builder.create_link_prediction_dataset()

# Split data
split_idx = int(0.8 * len(all_edges))
train_edges = all_edges[:split_idx]
train_labels = all_labels[:split_idx]
test_edges = all_edges[split_idx:]
test_labels = all_labels[split_idx:]

# Train
trainer = GNNTrainer(model, device=DEVICE)
best_precision = trainer.train(
    heterograph=heterograph,
    train_pairs=train_edges,
    train_labels=train_labels,
    test_pairs=test_edges,
    test_labels=test_labels,
    epochs=50,
    target_precision=0.85
)

print(f"✓ Training complete. Precision: {best_precision:.4f}")

# STEP 3: Make predictions
clinic_ai = TeleMedicineClinicAI(model, heterograph, graph_builder, DEVICE)

result = clinic_ai.predict_prescription_safety(
    drug_name='ASPIRIN',
    disease_name='DIABETES_TYPE2',
    symptom_list=['BLURRED_VISION']
)

print(f"Recommendation: {result['recommendation']}")
print(f"Safety Score: {result['safety_score']:.2%}")
print(f"Reasoning: {result['reasoning']}")
""")


# ============================================================================
# EXAMPLE 2: Use Preprocessed Data Without Re-downloading
# ============================================================================

"""
If you've already preprocessed the data, load it directly.
Much faster for iteration and experimentation.
"""

print("""
QUICK LOAD: Skip Preprocessing, Use Saved Data
================================================

from data_preprocessing import load_hetero_graph
from gnn_drug_disease_prediction import *

# Load preprocessed graph (from previous run)
heterograph, metadata = load_hetero_graph("./data/hetero_graph.pt")

print(f"Loaded graph with {metadata['num_drugs']} drugs, "
      f"{metadata['num_diseases']} diseases")

# Ready to train immediately
model = DrugDiseaseInteractionGNN(...)
trainer = GNNTrainer(model, DEVICE)
trainer.train(heterograph, ...)

# Saves 5-10 minutes of preprocessing!
""")


# ============================================================================
# EXAMPLE 3: Custom Data Integration
# ============================================================================

"""
Integrate your own drug-disease data instead of public sources.
"""

print("""
CUSTOM DATA: Use Your Own Drug-Disease Datasets
=================================================

from data_preprocessing import DataNormalizer, HeterogeneousGraphBuilder, RareDiseaseIdentifier
import pandas as pd

# Load your data
drugs_df = pd.read_csv("my_drugs.csv")  # Columns: drug_id, drug_name
diseases_df = pd.read_csv("my_diseases.csv")  # Columns: disease_id, disease_name
interactions_df = pd.read_csv("my_interactions.csv")  # Columns: drug_name, disease_name, safety_label

# Normalize
normalizer = DataNormalizer()
drugs_df = normalizer.normalize_drugs(drugs_df)
diseases_df = normalizer.normalize_diseases(diseases_df)
interactions_df = normalizer.normalize_interactions(interactions_df)

# Identify rare diseases
rare_identifier = RareDiseaseIdentifier(prevalence_threshold=5)
rare_disease_info = rare_identifier.identify_rare_diseases(interactions_df)

# Build graph
graph_builder = HeterogeneousGraphBuilder()
heterograph = graph_builder.build_graph(
    drugs_df, diseases_df, interactions_df, rare_disease_info
)

# Now train GNN on your data
# Same as steps above...
""")


# ============================================================================
# EXAMPLE 4: Inspect Preprocessed Data
# ============================================================================

"""
Understand what the preprocessing produced.
"""

print("""
DATA INSPECTION: Understand Your Preprocessed Graph
=====================================================

from data_preprocessing import load_hetero_graph
import pandas as pd

heterograph, metadata = load_hetero_graph()

# Inspect metadata
print(f"Dataset Info:")
print(f"  Created: {metadata['timestamp']}")
print(f"  Data sources: {metadata['data_sources']}")
print(f"  Drugs: {metadata['num_drugs']}")
print(f"  Diseases: {metadata['num_diseases']}")
print(f"  Rare diseases: {metadata['num_rare_diseases']}")
print(f"  Interactions: {metadata['num_interactions']}")

# Inspect graph structure
print(f"\\nGraph Structure:")
print(f"  Drug nodes: {heterograph['drug'].num_nodes}")
print(f"  Drug features: {heterograph['drug'].x.shape}")
print(f"  Disease nodes: {heterograph['disease'].num_nodes}")
print(f"  Disease features: {heterograph['disease'].x.shape}")
print(f"  Disease with rare embeddings: {metadata['num_rare_diseases']}")

if 'symptom' in heterograph.nodes:
    print(f"  Symptom nodes: {heterograph['symptom'].num_nodes}")

print(f"\\nEdge Types:")
for edge_type in heterograph.edge_types:
    print(f"  {edge_type}: {heterograph[edge_type].num_edges} edges")

print(f"\\nRare Diseases:")
for rare_disease in metadata['rare_diseases']:
    print(f"  - {rare_disease}")
""")


# ============================================================================
# EXAMPLE 5: Production Workflow
# ============================================================================

"""
Production setup: Download once, train often, monitor continuously.
"""

print("""
PRODUCTION WORKFLOW: Download → Cache → Train → Deploy
========================================================

# Step 1: Initial setup (run once)
# Download and preprocess large dataset
from data_preprocessing import DataPreprocessingPipeline

pipeline = DataPreprocessingPipeline(data_dir="./data")
heterograph, metadata = pipeline.run()
# This runs once, saves graph to disk

# Step 2: Training (run monthly with updated data)
# Load cached graph, retrain with new interactions
from data_preprocessing import load_hetero_graph
from gnn_drug_disease_prediction import *

heterograph, metadata = load_hetero_graph()

# Add new interactions discovered since last training
new_interactions = load_new_interactions()  # From clinical database
heterograph = update_heterograph(heterograph, new_interactions)

# Retrain
model = DrugDiseaseInteractionGNN(...)
trainer = GNNTrainer(model, DEVICE)
trainer.train(heterograph, ...)

# Save new model
torch.save(model.state_dict(), f"models/gnn_{date.today()}.pt")

# Step 3: Deployment (continuous)
# Load latest model, make predictions
clinic_ai = TeleMedicineClinicAI(model, heterograph, graph_builder, DEVICE)

# Prediction serving (via REST API)
@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    result = clinic_ai.predict_prescription_safety(
        data['drug'], data['disease'], data.get('symptoms', [])
    )
    return jsonify(result)

# Step 4: Monitoring (continuous)
# Track prediction quality, model drift
for prediction in predictions_log:
    track_metrics(prediction)
    if drift_detected():
        trigger_retraining()
""")


# ============================================================================
# EXAMPLE 6: Handle Missing Data
# ============================================================================

"""
Real datasets are messy. Handle missing values, duplicates, outliers.
"""

print("""
DATA QUALITY: Handle Missing Data & Duplicates
===============================================

from data_preprocessing import DataNormalizer
import pandas as pd

df = pd.read_csv("potentially_messy_data.csv")

# Handle missing values
df = df.dropna(subset=['drug_name', 'disease_name'])  # Remove empty rows
df = df[df['drug_name'].str.len() > 0]  # Remove empty strings

# Remove duplicates
df = df.drop_duplicates(subset=['drug_name', 'disease_name'], keep='first')

# Handle outliers (extreme scores)
if 'score' in df.columns:
    df = df[(df['score'] >= 0) & (df['score'] <= 1)]  # Valid prob range

# Handle whitespace
df['drug_name'] = df['drug_name'].str.strip()
df['disease_name'] = df['disease_name'].str.strip()

# Normalize through pipeline
normalizer = DataNormalizer()
df = normalizer.normalize_interactions(df)

print(f"Cleaned: {len(df)} valid interactions")
""")


# ============================================================================
# EXAMPLE 7: Evaluate Preprocessing Quality
# ============================================================================

"""
Assess quality of preprocessed data before training.
"""

print("""
QUALITY ASSESSMENT: Evaluate Preprocessed Data
================================================

from data_preprocessing import load_hetero_graph
import networkx as nx
from torch_geometric.utils import to_networkx

heterograph, metadata = load_hetero_graph()

# Convert to NetworkX for analysis
G = to_networkx(heterograph, to_undirected=True)

# Network statistics
print(f"Network Analysis:")
print(f"  Nodes: {G.number_of_nodes()}")
print(f"  Edges: {G.number_of_edges()}")
print(f"  Density: {nx.density(G):.4f}")
print(f"  Average degree: {sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}")

# Component analysis
components = list(nx.connected_components(G))
print(f"  Connected components: {len(components)}")

# Degree distribution
degrees = [G.degree(n) for n in G.nodes()]
print(f"  Degree range: {min(degrees)} - {max(degrees)}")
print(f"  Average degree: {sum(degrees) / len(degrees):.2f}")

# Graph quality
print(f"\\nData Quality Metrics:")
print(f"  Coverage: {metadata['num_interactions']} drug-disease pairs")
print(f"  Sparsity: {(1 - (metadata['num_interactions'] / (metadata['num_drugs'] * metadata['num_diseases']))) * 100:.1f}%")
print(f"  Rare disease handling: {metadata['num_rare_diseases']} identified")

# Recommendations
if len(components) > 1:
    print(f"⚠ Warning: {len(components)} disconnected components (consider linking)")
if metadata['num_rare_diseases'] == 0:
    print(f"⚠ Warning: No rare diseases identified (adjust prevalence_threshold)")
""")


# ============================================================================
# EXAMPLE 8: Update Graph with New Data
# ============================================================================

"""
Incrementally update preprocessed graph with new interactions.
"""

print("""
INCREMENTAL UPDATES: Add New Data Without Full Reprocessing
=============================================================

from data_preprocessing import load_hetero_graph, save_hetero_graph
import pandas as pd

# Load existing graph
heterograph, metadata = load_hetero_graph()

# Load new interactions from recent clinical studies
new_interactions = pd.read_csv("new_drug_disease_pairs_2024.csv")

# Add to existing graph
# 1. Add new nodes if needed
drug_to_idx = {drug: i for i, drug in enumerate(heterograph['drug'].x.shape[0])}
disease_to_idx = {disease: i for i, disease in enumerate(heterograph['disease'].x.shape[0])}

# 2. Append new edges
new_src = []
new_dst = []
for _, row in new_interactions.iterrows():
    drug = row['drug_name']
    disease = row['disease_name']
    if drug not in drug_to_idx:
        # Add new drug node
        new_idx = len(drug_to_idx)
        drug_to_idx[drug] = new_idx
        # Extend feature matrix
        new_feature = torch.randn(1, heterograph['drug'].x.shape[1])
        heterograph['drug'].x = torch.cat([heterograph['drug'].x, new_feature])
    
    # Similar for disease...
    
    new_src.append(drug_to_idx[drug])
    new_dst.append(disease_to_idx[disease])

# 3. Merge with old edges
old_edges = heterograph[('drug', 'interact_safe', 'disease')].edge_index
new_edges = torch.tensor([new_src, new_dst], dtype=torch.long)
merged_edges = torch.cat([old_edges, new_edges], dim=1)
heterograph[('drug', 'interact_safe', 'disease')].edge_index = merged_edges

# 4. Update metadata
metadata['num_interactions'] += len(new_interactions)
metadata['num_drugs'] = heterograph['drug'].num_nodes
metadata['num_diseases'] = heterograph['disease'].num_nodes

# 5. Save updated graph
save_hetero_graph(heterograph, metadata)

print(f"✓ Updated graph with {len(new_interactions)} new interactions")
""")


# ============================================================================
# QUICK REFERENCE: Command Cheat Sheet
# ============================================================================

print("""
═══════════════════════════════════════════════════════════════════════
QUICK REFERENCE: Data Preprocessing Commands
═══════════════════════════════════════════════════════════════════════

DOWNLOAD & PREPROCESS:
  python data_preprocessing.py
  → Downloads from DisGeNET/DrugBank/OpenFDA
  → Builds heterograph, saves to ./data/hetero_graph.pt

LOAD PREPROCESSED DATA:
  from data_preprocessing import load_hetero_graph
  heterograph, metadata = load_hetero_graph()

TRAIN GNN:
  from gnn_drug_disease_prediction import *
  model = DrugDiseaseInteractionGNN(input_dims, hidden_dim=64)
  trainer = GNNTrainer(model, DEVICE)
  trainer.train(heterograph, train_edges, train_labels, ...)

MAKE PREDICTIONS:
  clinic_ai = TeleMedicineClinicAI(model, heterograph, ...)
  result = clinic_ai.predict_prescription_safety('ASPIRIN', 'DIABETES_TYPE2')

INSPECT DATA:
  print(f"Drugs: {heterograph['drug'].num_nodes}")
  print(f"Diseases: {heterograph['disease'].num_nodes}")
  print(f"Edges: {heterograph.edge_types}")

SAVE NEW MODEL:
  torch.save(model.state_dict(), "models/gnn_v2.pt")

LOAD SAVED MODEL:
  model.load_state_dict(torch.load("models/gnn_v2.pt"))

═══════════════════════════════════════════════════════════════════════
""")

if __name__ == "__main__":
    print(__doc__)
    print("\nFor complete integration example, see data_preprocessing.py::main()")
    print("\nTo run the full pipeline:")
    print("  python data_preprocessing.py")
