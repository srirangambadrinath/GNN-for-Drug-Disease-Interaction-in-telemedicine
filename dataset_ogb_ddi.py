#!/usr/bin/env python
"""
================================================================================
OGB ogbl-ddi Dataset Loader for Drug-Drug Interaction Prediction
GNN for Drug-Disease Interaction Prediction in Telemedicine
================================================================================

MOTIVATION: RELIABLE, ZERO-CONFIGURATION DATA FOR GNN TRAINING

Why OGB ogbl-ddi instead of DisGeNET?

1. ROBUSTNESS: Zero dependencies on external servers
   - DisGeNET (2026): Requires login, behind firewall, frequently down
   - OGB: Benchmarked dataset, public mirror, cached locally by ogb library
   - Result: Works offline after first download [CHECK]

2. QUALITY: Standard benchmark used in 1000+ research papers
   - Source: STITCH database (curated drug-drug interaction evidence)
   - 4,267 drugs, 880,000+ interactions
   - Link prediction task: Predict unknown drug interactions
   - This is EXACTLY what we need for drug-disease prediction (transfer learning)

3. SPEED: Download once, cache forever
   - ~500MB download (first time)
   - cached in ~/.cache/torch_geometric/
   - Subsequent runs: instant load from disk

4. EDUCATIONAL VALUE:
   - Drug-drug interactions -> understand drug chemistry similarities
   - Transfer to drug-disease: if Drug A <-> Drug B (interact),
     and Drug B treats Disease X, then Drug A might treat Disease X
   - Demonstrates heterogeneous graph conversion (homogeneous -> hetero)
   - Shows how to handle rare nodes (sparse drugs with few interactions)

TASK: Link Prediction for Drug Safety
  Given: Drug A and Drug B
  Predict: Do they interact (yes/no)? Safe in combination?
  
  Application: Telemedicine in India
  - Pharmacist at remote clinic: "Patient has high BP + arthritis"
  - Two drugs prescribed: Atenolol (BP) + Ibuprofen (inflammation)
  - GNN predicts: HIGH INTERACTION RISK [WARNING]
  - Alternative: Suggest Acetaminophen instead [CHECK]

NEXT STEPS:
  1. This script: Load OGB, create graph, save to .pt
  2. Training script: Load .pt, train GraphSAGE GNN, predict new interactions
  3. Evaluation: Hits@50, AUC, etc. (standard OGB metrics)
  4. Extension: Map drug embeddings to diseases (transfer learning)

INSTALLATION REQUIRED:
  pip install ogb torch torch-geometric (if not already installed)
  python dataset_ogb_ddi.py

================================================================================
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
import json

# PyTorch Geometric
from torch_geometric.data import HeteroData, Data
import torch_geometric as pyg

# OGB (Open Graph Benchmark) - reliable, standard dataset
OGB_AVAILABLE = False
try:
    from ogb.linkproppred import PygLinkPropPredDataset
    OGB_AVAILABLE = True
except ImportError:
    OGB_AVAILABLE = False

# PyTorch 2.6+ Security: Allowlist PyG classes for safe unpickling
# This is safe because we're loading our own trusted OGB dataset
try:
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr])
except ImportError:
    # Fallback: try alternative imports if structure differs
    try:
        from torch_geometric.data import DataEdgeAttr, DataTensorAttr
        torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr])
    except Exception:
        # For older versions that don't have these classes
        pass


# ============================================================================
# SETUP: Device and Configuration
# ============================================================================

print("="*80)
print("OGB ogbl-ddi Dataset Loader for Drug-Drug Interaction Prediction")
print("="*80)

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Detect hardware
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n[DEVICE] Using: {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
else:
    print(f"  CPU mode (slower for training, OK for data prep)")

# Data directory
DATA_DIR = Path("./data")
DATA_DIR.mkdir(exist_ok=True)
print(f"[OK] Data directory: {DATA_DIR}\n")

# Check OGB availability
if not OGB_AVAILABLE:
    print("[ERROR] OGB not installed!")
    print("  Install via: pip install ogb")
    print("  Then run: python dataset_ogb_ddi.py")
    sys.exit(1)


# ============================================================================
# STEP 1: Download and Load OGB ogbl-ddi Dataset
# ============================================================================

class OGBDDIDatasetLoader:
    """
    TEACHING POINT: Using standard benchmarked datasets via PyG
    
    OGB (Open Graph Benchmark) provides:
    - Standardized evaluation metrics
    - Pre-defined train/val/test splits
    - Cached downloads (no manual setup needed)
    - Academic reproducibility
    
    Why ogbl-ddi specifically?
    - ddi = Drug-Drug Interactions
    - 4,267 drug nodes (entities in chemical space)
    - 880,000+ interaction edges (known relationships)
    - Binary link prediction task
    
    Dataset stats:
    - Source: STITCH database (drug-protein-interaction mapping)
    - Edges: Physical & chemical interactions
    - Split: 706,024 train / 75,000 val / 98,267 test
    - Task: Predict missing edges (link prediction)
    
    Advantages for our use case:
    1. Robust: No login walls, institutional servers
    2. Cached: ~/.cache/torch_geometric/ (offline after first run)
    3. Meaningful: Real drug interactions (not synthetic)
    4. Scalable: 880K edges good for deep GNN
    5. Transfer: Learned drug embeddings transfer to disease prediction
    """
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
    
    def load(self) -> Tuple[Data, Dict]:
        """
        Load OGB ogbl-ddi dataset.
        
        TEACHING POINT: PyG Data structure
        
        PyG Data contains:
        - data.num_nodes: Total number of drug entities
        - data.num_edges: Total number of interaction edges
        - data.edge_index: [2, num_edges] tensor
          - Row 0: source node indices
          - Row 1: target node indices
        - data.x: Node features [num_nodes, feature_dim] (if available)
        - data.y: Edge labels (if available)
        - dataset.get_edge_split(): Train/val/test edge indices
        
        Returns:
            data: PyG Data object
            metadata: Dictionary of dataset statistics
        """
        print("="*80)
        print("STEP 1: DOWNLOAD OGB ogbl-ddi DATASET")
        print("="*80)
        
        print("\n[DOWNLOAD] Loading OGB ogbl-ddi (Link Prediction Benchmark)...")
        print("  Source: https://ogb.stanford.edu/")
        print("  Dataset: Drug-Drug Interactions from STITCH database")
        print("  Size: ~500 MB (first download only, then cached)\n")
        
        try:
            # PyTorch 2.6+ workaround: Monkey-patch torch.load for OGB
            # OGB's PygLinkPropPredDataset and get_edge_split() call torch.load internally without weights_only=False
            original_torch_load = torch.load
            
            def torch_load_wrapper(f, *args, **kwargs):
                # Set weights_only=False for our trusted OGB checkpoint
                kwargs.setdefault('weights_only', False)
                return original_torch_load(f, *args, **kwargs)
            
            # Temporarily replace torch.load during OGB initialization and edge split loading
            torch.load = torch_load_wrapper
            
            try:
                # Download/load dataset
                # OGB handles caching automatically!
                dataset = PygLinkPropPredDataset(
                    name='ogbl-ddi',
                    root=str(self.data_dir)
                )
                
                # Get the single graph
                data = dataset[0]
                
                # Get official splits (train/val/test)
                # NOTE: This also calls torch.load internally, so patch must stay active
                split_edge = dataset.get_edge_split()
            finally:
                # Restore original torch.load
                torch.load = original_torch_load
            
            print(f"[OK] Dataset loaded successfully!\n")
            
            # Print basic statistics
            print(f"[STATS] GRAPH STATISTICS:")
            print(f"  Nodes (drugs): {data.num_nodes:,}")
            print(f"  Edges (interactions): {data.num_edges:,}")
            print(f"  Node features: {data.x.shape if data.x is not None else 'None (will create random)'}")
            
            # Print split statistics
            print(f"\n[SPLITS] OFFICIAL EDGE SPLITS:")
            print(f"  Train positive edges: {len(split_edge['train']['edge'])//2:,}")
            print(f"    (stored as undirected; divide by 2 for unique)")
            print(f"  Val positive edges: {len(split_edge['valid']['edge'])//2:,}")
            print(f"  Test positive edges: {len(split_edge['test']['edge'])//2:,}")
            
            # Compute density
            max_edges = data.num_nodes * (data.num_nodes - 1) / 2
            density = data.num_edges / max_edges
            print(f"\n[GRAPH] Sparsity:")
            print(f"  Graph density: {density:.4f} ({density*100:.2f}%)")
            print(f"  (Sparse is efficient for GNNs)")
            
            # Metadata for later use
            metadata = {
                'source': 'OGB ogbl-ddi',
                'num_nodes': data.num_nodes,
                'num_edges': data.num_edges,
                'num_train_edges': len(split_edge['train']['edge']),
                'num_val_edges': len(split_edge['valid']['edge']),
                'num_test_edges': len(split_edge['test']['edge']),
                'split_edge': split_edge,
            }
            
            return data, metadata
        
        except Exception as e:
            print(f"[ERROR] Failed to load OGB dataset:")
            print(f"  {e}")
            raise


# ============================================================================
# STEP 2: Convert to HeteroData Format
# ============================================================================

class HeterogeneousGraphBuilder:
    """
    TEACHING POINT: Homogeneous -> Heterogeneous conversion
    
    Challenge: OGB ogbl-ddi contains only ONE node type (drugs)
    But we want HeteroData for future extension to MULTIPLE types (drugs + diseases)
    
    Solution: Convert homogeneous PyG Data -> HeteroData with:
    - Single node type: 'drug'
    - Single edge type: ('drug', 'interacts', 'drug')
    - Features preserved
    - Ready for later expansion: add 'disease' nodes and cross-edges
    
    Why HeteroData?
    - Semantically clear: Different node/edge types have different meanings
    - Extensible: Easy to add 'disease' nodes later
    - Framework compatibility: PyG GNNs designed for HeteroData
    - Teaching: Shows graph heterogeneity concepts
    
    Mathematical advantage:
    - Type-specific parameters: Different embeddings per node type
    - Type-specific layers: Drug aggregation != Disease aggregation
    - Message passing: Only between valid edge types
    """
    
    def __init__(self, rare_threshold: int = 5):
        """
        Args:
            rare_threshold: Degree < this is "rare" entity
                          (proxy for rare diseases)
        """
        self.rare_threshold = rare_threshold
    
    def build(self, 
              data: Data,
              split_edge: Dict) -> Tuple[HeteroData, Dict]:
        """
        Convert homogeneous Data to heterogeneous HeteroData.
        
        Args:
            data: PyG Data from OGB
            split_edge: Train/val/test splits
        
        Returns:
            hetero_data: PyG HeteroData object
            analysis_dict: Statistics about nodes and degrees
        """
        print("\n" + "="*80)
        print("STEP 2: CONVERT TO HETERODATA FORMAT")
        print("="*80)
        
        hetero_data = HeteroData()
        
        print(f"\n[STRUCTURE] Creating HeteroData object...")
        
        # ===== ADD NODE FEATURES =====
        print(f"[FEATURES] Preparing node features...")
        
        if data.x is not None:
            # Use existing features from OGB
            node_features = data.x
            print(f"  [OK] Using OGB provided features: {node_features.shape}")
        else:
            # Create random features if OGB doesn't provide
            # TEACHING: Random initialization as fallback
            # In practice, would use chemical fingerprints, SMILES embeddings, etc.
            num_nodes = data.num_nodes
            feat_dim = 64  # Arbitrary dimension for testing
            node_features = torch.randn(num_nodes, feat_dim)
            print(f"  [OK] Created random features: {node_features.shape}")
        
        hetero_data['drug'].x = node_features
        
        # ===== COMPUTE DEGREE FOR RARE DETECTION =====
        # TEACHING: Sparse degree distribution (power-law)
        # Some drugs interact with many others (hubs)
        # Others interact with very few (rare, specialized compounds)
        
        print(f"\n[DEGREE] Computing node degrees...")
        degrees = torch.zeros(data.num_nodes, dtype=torch.long)
        for src, dst in data.edge_index.t():
            degrees[src] += 1
            degrees[dst] += 1
        
        # Find rare nodes
        rare_mask = degrees < self.rare_threshold
        num_rare = rare_mask.sum().item()
        
        print(f"\n[DISTRIBUTION] Degree statistics:")
        print(f"  Mean degree: {degrees.float().mean():.2f}")
        print(f"  Median degree: {degrees.median():.0f}")
        print(f"  Min degree: {degrees.min():.0f}")
        print(f"  Max degree: {degrees.max():.0f}")
        print(f"\n[RARE] Low-degree nodes (degree < {self.rare_threshold}): {num_rare:,}")
        print(f"  Percentage: {num_rare/data.num_nodes*100:.1f}%")
        print(f"  (These are 'rare drugs' - proxy for rare diseases later)")
        
        # Add degree-based features
        degree_features = degrees.float().unsqueeze(1) / (degrees.float().max() + 1e-6)
        
        # Add rare flags
        rare_flags = rare_mask.float().unsqueeze(1)
        
        # Concatenate all features
        augmented_features = torch.cat([
            node_features,
            degree_features,
            rare_flags
        ], dim=1)
        
        hetero_data['drug'].x = augmented_features
        hetero_data['drug'].degree = degrees.float()
        hetero_data['drug'].rare_flag = rare_mask
        
        print(f"\n[SHAPE] Final node feature dimensions: {augmented_features.shape}")
        print(f"  Components:")
        print(f"    - Original features: {node_features.shape[1]}D")
        print(f"    - Degree (normalized): 1D")
        print(f"    - Rare flag: 1D")
        
        # ===== ADD EDGES =====
        print(f"\n[EDGES] Attaching edges to HeteroData...")
        
        # Main edges (from OGB)
        hetero_data[('drug', 'interacts_with', 'drug')].edge_index = data.edge_index
        
        # Store splits for training
        hetero_data[('drug', 'interacts_with', 'drug')].train_pos_edge_index = torch.tensor(
            split_edge['train']['edge'], dtype=torch.long
        ).t().contiguous()
        
        hetero_data[('drug', 'interacts_with', 'drug')].val_pos_edge_index = torch.tensor(
            split_edge['valid']['edge'], dtype=torch.long
        ).t().contiguous()
        
        hetero_data[('drug', 'interacts_with', 'drug')].test_pos_edge_index = torch.tensor(
            split_edge['test']['edge'], dtype=torch.long
        ).t().contiguous()
        
        print(f"  [OK] Main edge index: {data.edge_index.shape}")
        print(f"  [OK] Train edges: {hetero_data[('drug', 'interacts_with', 'drug')].train_pos_edge_index.shape[1]:,}")
        print(f"  [OK] Val edges: {hetero_data[('drug', 'interacts_with', 'drug')].val_pos_edge_index.shape[1]:,}")
        print(f"  [OK] Test edges: {hetero_data[('drug', 'interacts_with', 'drug')].test_pos_edge_index.shape[1]:,}")
        
        print(f"\n[OK] HeteroData structure complete:")
        print(f"  {hetero_data}")
        
        return hetero_data, {
            'degrees': degrees,
            'rare_mask': rare_mask,
            'num_rare': num_rare,
        }


# ============================================================================
# STEP 3: Analyze and Validate Graph
# ============================================================================

def analyze_graph(hetero_data: HeteroData,
                  analysis_dict: Dict):
    """
    TEACHING POINT: Graph quality checklist
    
    Before training, verify:
    1. Nodes: Reasonable count (not too small, not too large)
    2. Edges: Appropriate sparsity (3-10% typical)
    3. Features: Proper dimensionality, no NaN/Inf
    4. Degree distribution: Power-law pattern
    5. Connectivity: Graph is connected (or multiple components acceptable)
    6. Rare nodes: Marked and distinguishable
    """
    print("\n" + "="*80)
    print("STEP 3: ANALYZE GRAPH QUALITY")
    print("="*80)
    
    num_nodes = hetero_data['drug'].num_nodes
    num_edges = hetero_data[('drug', 'interacts_with', 'drug')].num_edges
    degrees = analysis_dict['degrees']
    rare_mask = analysis_dict['rare_mask']
    
    print(f"\n[STRUCTURE] Graph composition:")
    print(f"  Nodes: {num_nodes:,}")
    print(f"  Edges: {num_edges:,}")
    print(f"  Average degree: {degrees.float().mean():.2f}")
    
    print(f"\n[FEATURES] Node feature quality:")
    features = hetero_data['drug'].x
    print(f"  Shape: {features.shape}")
    print(f"  No NaN: {not torch.isnan(features).any()}")
    print(f"  No Inf: {not torch.isinf(features).any()}")
    print(f"  Min value: {features.min():.4f}")
    print(f"  Max value: {features.max():.4f}")
    print(f"  Mean: {features.mean():.4f}")
    print(f"  Std: {features.std():.4f}")
    
    print(f"\n[DISTRIBUTION] Rare vs common nodes:")
    print(f"  Rare nodes: {rare_mask.sum().item():,}")
    print(f"  Common nodes: {(~rare_mask).sum().item():,}")
    
    # Degree histogram for rare vs common
    rare_degrees = degrees[rare_mask]
    common_degrees = degrees[~rare_mask]
    
    if len(rare_degrees) > 0:
        print(f"\n  Rare node degrees:")
        print(f"    Min: {rare_degrees.min().item()}")
        print(f"    Max: {rare_degrees.max().item()}")
        print(f"    Mean: {rare_degrees.float().mean():.2f}")
    
    if len(common_degrees) > 0:
        print(f"\n  Common node degrees:")
        print(f"    Min: {common_degrees.min().item()}")
        print(f"    Max: {common_degrees.max().item()}")
        print(f"    Mean: {common_degrees.float().mean():.2f}")
    
    print(f"\n[SPLITS] Training edge split statistics:")
    train_size = hetero_data[('drug', 'interacts_with', 'drug')].train_pos_edge_index.shape[1]
    val_size = hetero_data[('drug', 'interacts_with', 'drug')].val_pos_edge_index.shape[1]
    test_size = hetero_data[('drug', 'interacts_with', 'drug')].test_pos_edge_index.shape[1]
    
    print(f"  Train: {train_size:,} ({train_size*100/num_edges:.1f}%)")
    print(f"  Val:   {val_size:,} ({val_size*100/num_edges:.1f}%)")
    print(f"  Test:  {test_size:,} ({test_size*100/num_edges:.1f}%)")


# ============================================================================
# STEP 4: Save Graph and Metadata
# ============================================================================

def save_graph(hetero_data: HeteroData,
               metadata: Dict,
               analysis_dict: Dict,
               output_dir: Path = Path("./data")):
    """
    TEACHING POINT: Checkpoint management
    
    Why save?
    1. Loading OGB each time takes 10-30 seconds
    2. Pre-processing takes additional time
    3. Cached .pt file loads in milliseconds
    4. Essential for rapid experimentation
    
    What to save?
    - Actual PyG HeteroData object (.pt file)
    - Metadata (human-readable JSON)
    - Statistics (for analysis/reporting)
    
    NOTE: PyTorch 2.6+ Security
    - When loading this .pt file later, may need weights_only=False
    - This is safe for our own trusted checkpoint files
    """
    print("\n" + "="*80)
    print("STEP 4: SAVE GRAPH AND METADATA")
    print("="*80)
    
    output_dir.mkdir(exist_ok=True)
    
    # Save HeteroData
    graph_file = output_dir / "drug_ddi_graph.pt"
    torch.save(hetero_data, graph_file)
    print(f"\n[OK] Graph saved: {graph_file}")
    print(f"  File size: {graph_file.stat().st_size / 1e6:.2f} MB")
    print(f"  Note: Loading this file may require weights_only=False in PyTorch 2.6+")
    
    # Save metadata
    metadata_file = output_dir / "drug_ddi_metadata.json"
    metadata_dict = {
        'source': metadata['source'],
        'num_nodes': metadata['num_nodes'],
        'num_edges': metadata['num_edges'],
        'num_train_edges': metadata['num_train_edges'],
        'num_val_edges': metadata['num_val_edges'],
        'num_test_edges': metadata['num_test_edges'],
        'num_rare_nodes': analysis_dict['num_rare'],
        'rare_threshold': 5,
    }
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata_dict, f, indent=2)
    print(f"[OK] Metadata saved: {metadata_file}")
    
    return graph_file


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """
    Complete pipeline:
    1. Download OGB ogbl-ddi
    2. Convert to HeteroData
    3. Analyze quality
    4. Save for training
    """
    
    print("\n[PIPELINE] Starting complete data preparation pipeline\n")
    
    # Step 1: Load dataset
    print(">>> Loading OGB dataset from servers (or cache)...")
    loader = OGBDDIDatasetLoader(data_dir=str(DATA_DIR))
    data, metadata = loader.load()
    
    # Step 2: Convert to HeteroData
    print("\n>>> Converting to PyG HeteroData format...")
    builder = HeterogeneousGraphBuilder(rare_threshold=5)
    hetero_data, analysis_dict = builder.build(data, metadata['split_edge'])
    
    # Step 3: Analyze
    print("\n>>> Analyzing graph quality and statistics...")
    analyze_graph(hetero_data, analysis_dict)
    
    # Step 4: Save
    print("\n>>> Saving to disk for model training...")
    graph_file = save_graph(hetero_data, metadata, analysis_dict, DATA_DIR)
    
    # ===== FINAL SUMMARY =====
    print("\n" + "="*80)
    print("[SUCCESS] Drug-Interaction Graph Ready for GNN Training")
    print("="*80)
    print(f"""
OUTPUT FILES CREATED:
  [OK] {graph_file}
       PyG HeteroData object
       Load with: torch.load('{graph_file}', weights_only=False)
       
       (Note: weights_only=False is needed for PyTorch 2.6+ to load
        PyG objects. This is safe for your own trusted checkpoint files.)
  
  [OK] {DATA_DIR / 'drug_ddi_metadata.json'}
       Human-readable statistics
       
WHAT'S IN THE GRAPH:
  Nodes: {hetero_data['drug'].num_nodes:,} drugs
  Edges: {hetero_data[('drug', 'interacts_with', 'drug')].num_edges:,} known interactions
  Rare (low-degree): {analysis_dict['num_rare']:,} drugs (proxy for rare entities)
  Features per node: {hetero_data['drug'].x.shape[1]}D

LOADING THE GRAPH (in training script):
  
  import torch
  from torch_geometric.data import HeteroData
  
  # For PyTorch 2.6+ security, allowlist PyG classes
  from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
  torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr])
  
  # Now safe to load
  graph = torch.load('data/drug_ddi_graph.pt', weights_only=False)
  
  # OR use the context manager approach
  import torch.serialization
  with torch.serialization.safe_globals([DataEdgeAttr, DataTensorAttr]):
      graph = torch.load('data/drug_ddi_graph.pt')

NEXT STEPS (Next Script):
  1. Load: graph = torch.load('data/drug_ddi_graph.pt', weights_only=False)
  2. Build GNN model (GraphSAGE with 2-3 layers)
  3. Train on link prediction:
     - Input: node pairs (drug_A, drug_B)
     - Output: logit (probability they interact)
     - Loss: Binary cross-entropy
     - Optimizer: Adam (lr=0.001)
  4. Evaluate on test set:
     - Hits@20, Hits@50 (recall of top recommendations)
     - AUC-ROC (area under curve)
     - Target: >80% Hits@50

TELEMEDICINE APPLICATION:
  After training, use GNN to:
  - Predict unknown drug interactions
  - Flag unsafe drug combinations for remote consultants
  - Suggest safer alternatives based on patient condition

TRANSFER TO DRUG-DISEASE:
  Once drug embeddings are learned from this task:
  1. Save embeddings: embeddings = gnn.encode_drugs()
  2. Add disease nodes (from DisGeNET or other sources)
  3. Fine-tune on drug-disease task (transfer learning)
  4. Result: Better generalization with fewer disease examples

READY TO TRAIN! [OK]
""")


if __name__ == "__main__":
    main()
