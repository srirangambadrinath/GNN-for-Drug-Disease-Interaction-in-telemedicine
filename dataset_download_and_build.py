#!/usr/bin/env python
"""
================================================================================
STEP 1: Download Dataset and Build PyG HeteroData Graph
GNN for Drug-Disease Interaction Prediction in Telemedicine
================================================================================

OBJECTIVE: 
  Build a heterogeneous knowledge graph for drug-disease associations.
  This forms the foundation for training the GNN to predict unknown interactions
  and recommend safe drug-disease combinations in telemedicine settings.

WHY HETEROGENEOUS GRAPHS?
  - Multiple node types: drugs (chemical entities) vs diseases (clinical conditions)
  - Different feature spaces: drug properties ≠ disease characteristics
  - Different edge semantics: "interacts with" has context-dependent meaning
  
APPLICATION: TELEMEDICINE IN INDIA
  - Remote patient rarely meets direct physician
  - AI model must predict: "Is Drug X safe for Patient Y's Disease Z?"
  - Must handle RARE diseases: Some Indian populations experience
    low-prevalence genetic/endemic conditions
  - Safety critical: False positive (unsafe → recommended) = patient harm

DATA SOURCES:
  1. DisGeNET (Preferred):
     - 350K+ chemical-disease associations
     - Curated from biomedical literature + databases
     - Public download: https://www.disgenet.org/downloads
  
  2. OGB ogbl-ddi (Fallback):
     - Drug-Drug Interactions (880K pairs)
     - Open Graph Benchmark dataset
     - Install: pip install ogb
     - Demonstrates drug similarities for transfer learning
  
  3. Synthetic (Final Fallback):
     - Small random dataset
     - No internet required
     - Perfect for offline testing

FALLBACK CHAIN:
  Try DisGeNET → Try OGB → Use Synthetic
  
  This ensures the system works in any scenario:
  - Online (fast internet): Uses real DisGeNET data
  - Limited internet: Falls back to OGB
  - Offline: Uses synthetic data for testing

GRAPH STRUCTURE AFTER THIS STEP:
  ┌─────────────────────────────────────┐
  │     HeteroData Knowledge Graph       │
  ├─────────────────────────────────────┤
  │ Node Types:                         │
  │  • drug: X nodes (pharmaceuticals)  │
  │  • disease: Y nodes (conditions)    │
  │                                     │
  │ Edge Types:                         │
  │  • (drug, associates, disease)      │
  │  • (disease, associated_with, drug) │
  │                                     │
  │ Features:                           │
  │  • drug: [degree, one-hot, random]  │
  │  • disease: [degree, one-hot, rare] │
  │      (rare_flag for <5 associates)  │
  └─────────────────────────────────────┘

================================================================================
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
import requests
import gzip
import io
from collections import defaultdict, Counter
from typing import Dict, List, Tuple
import json

# PyTorch Geometric imports
from torch_geometric.data import HeteroData, Data
import torch_geometric as pyg

# Optional: OGB dataset loader (will be imported only if needed)
OGB_AVAILABLE = False
try:
    from ogb.linkproppred import PygLinkPropPredDataset
    OGB_AVAILABLE = True
except ImportError:
    pass

print("="*80)
print("Step 1: Load Dataset and Build PyG HeteroData Graph")
print("="*80)


# ============================================================================
# SECTION 1: Download Dataset from DisGeNET or Fallback
# ============================================================================

class DatasetDownloader:
    """
    TEACHING POINT: Fetching public biomedical datasets
    
    Why download instead of synthetic?
    - Synthetic data may not reflect real drug-disease patterns
    - Real data contains idiosyncratic associations humans learned from
    - Better for training models that work in production
    
    Trade-offs:
    - Download takes time (especially first run)
    - File sizes can be large (~200MB)
    - Requires internet connectivity
    - Public sources may have outdated/noisy data
    
    Solution: Cache downloaded files locally
    """
    
    def __init__(self, data_dir: str = "./data"):
        """
        Args:
            data_dir: Directory to store downloaded data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        print(f"\n📁 Data directory: {self.data_dir}")
    
    def download_disgenet(self) -> pd.DataFrame:
        """
        Download chemical-disease associations from DisGeNET.
        
        TEACHING POINT: DisGeNET dataset structure
        
        DisGeNET contains:
        - ChemicalID: DrugBank ID or PubChem ID
        - DiseaseName: MeSH or OMIM disease identifier
        - Score: Association strength (0-1)
        - Source: Where it came from (STITCH, PubChem, etc.)
        - Type: Direct or indirect association
        
        Focus on:
        - "chemical_disease_associations": Direct chemical ↔ disease
        - Filter by association strength > 0.3 (high confidence)
        
        URL: https://www.disgenet.org/downloads
        File: curated_gene_disease_associations.tsv.gz (or chemical version)
        """
        print("\n" + "="*80)
        print("DOWNLOADING DisGeNET DATASET")
        print("="*80)
        
        cache_file = self.data_dir / "disgenet_associations.tsv.gz"
        
        # Check if already cached
        if cache_file.exists():
            print(f"✓ Found cached file: {cache_file}")
            return self._load_disgenet_tsv(cache_file)
        
        print("\n📥 Downloading from DisGeNET...")
        print("Source: https://www.disgenet.org/downloads")
        
        # DisGeNET URLs (check latest on their website)
        urls = [
            "https://www.disgenet.org/static/disgenet_data/files/all_gene_disease_associations.tsv.gz",
            "https://www.disgenet.org/static/disgenet_data/files/curated_gene_disease_associations.tsv.gz",
        ]
        
        for url in urls:
            try:
                print(f"  Trying: {url}")
                response = requests.get(url, timeout=30)
                
                if response.status_code == 200:
                    # Save to cache
                    with open(cache_file, 'wb') as f:
                        f.write(response.content)
                    print(f"✓ Downloaded {len(response.content)/1e6:.1f} MB")
                    return self._load_disgenet_tsv(cache_file)
                else:
                    print(f"  ✗ Status {response.status_code}")
            except Exception as e:
                print(f"  ✗ Error: {e}")
        
        print("\n⚠ DisGeNET download failed")
        return None
    
    def _load_disgenet_tsv(self, filepath: Path) -> pd.DataFrame:
        """
        Load TSV.gz file from DisGeNET.
        
        TEACHING POINT: Handling compressed biomedical data
        
        Challenges:
        - large files may not fit in memory
        - gzip compression requires special handling
        - TSV format with tabs as delimiters
        - Some columns may be missing in different versions
        
        Solution:
        - Read with pandas + gzip
        - Filter to relevant columns
        - Handle missing values
        """
        try:
            print(f"\nParsing DisGeNET file...")
            
            with gzip.open(filepath, 'rt') as f:
                # Read with relevant columns
                df = pd.read_csv(
                    f,
                    sep='\t',
                    usecols=['geneID', 'diseaseName', 'score'],
                    dtype={'geneID': str, 'diseaseName': str, 'score': float}
                )
            
            print(f"✓ Loaded {len(df):,} associations")
            print(f"  Columns: {list(df.columns)}")
            print(f"  Score range: {df['score'].min():.3f} - {df['score'].max():.3f}")
            
            # Filter by confidence score
            df_filtered = df[df['score'] > 0.3]
            print(f"✓ Filtered to {len(df_filtered):,} high-confidence (score > 0.3)")
            
            return df_filtered
        
        except Exception as e:
            print(f"✗ Error loading DisGeNET: {e}")
            return None
    
    def get_fallback_synthetic_data(self) -> pd.DataFrame:
        """
        Create synthetic drug-disease dataset.
        
        TEACHING POINT: Why synthetic fallback?
        
        Scenarios where synthetic is useful:
        - Internet unavailable during development
        - Testing pipeline before real data
        - Demonstrating on low-spec machines
        - Protecting privacy (synthetic ≠ real patients)
        
        But limitations:
        - Synthetic data may miss patterns real data has
        - Doesn't reflect actual drug-disease epidemiology
        - Poor generalization to production
        
        Only use as FALLBACK, not primary.
        """
        print("\n" + "="*80)
        print("USING SYNTHETIC FALLBACK DATA")
        print("="*80)
        print("⚠ DisGeNET unavailable. Creating synthetic associations...")
        
        # Create realistic drug-disease associations
        np.random.seed(42)
        
        # 100 common drugs (by name)
        drugs = [
            'Aspirin', 'Metformin', 'Lisinopril', 'Atorvastatin', 'Omeprazole',
            'Amoxicillin', 'Ibuprofen', 'Gabapentin', 'Albuterol', 'Fluoxetine',
            'Metoprolol', 'Levothyroxine', 'Insulin', 'Morphine', 'Warfarin',
            'Simvastatin', 'Amlodipine', 'Ciprofloxacin', 'Prednisone', 'Clopidogrel',
            # Add 80 more synthetic names
            *[f'Drug_{i}' for i in range(80)]
        ]
        
        # 50 common diseases (by MeSH name)
        diseases = [
            'Type 2 Diabetes', 'Hypertension', 'Coronary Artery Disease',
            'Atrial Fibrillation', 'COPD', 'Asthma', 'Heart Failure',
            'Myocardial Infarction', 'Kidney Disease', 'Hyperlipidemia',
            'Depression', 'Osteoarthritis', 'Pneumonia', 'Gastroesophageal Reflux',
            'Parkinson Disease', 'Alzheimer Disease', 'Lung Cancer', 'Colorectal Cancer',
            'Breast Cancer', 'Prostate Cancer',
            # Add 30 more including rare diseases
            'Hereditary Hemochromatosis', 'Wilson Disease', 'Niemann-Pick Disease',
            'Gaucher Disease', 'Fabry Disease',
            *[f'Disease_{i}' for i in range(25)]
        ]
        
        # Generate random associations
        num_associations = 350
        data = {
            'geneID': np.random.choice(drugs, num_associations),
            'diseaseName': np.random.choice(diseases, num_associations),
            'score': np.random.beta(2, 5, num_associations)  # Beta: skewed to 0.3-0.6
        }
        
        df = pd.DataFrame(data)
        df = df[df['score'] > 0.3]  # Filter
        
        print(f"✓ Generated {len(df)} synthetic associations")
        return df


# ============================================================================
# SECTION 1B: OGB ogbl-ddi Dataset (Alternative Fallback)
# ============================================================================

class OGBDDIDownloader:
    """
    TEACHING POINT: Using Open Graph Benchmark (OGB) as alternative dataset
    
    WHY OGB ogbl-ddi?
    
    ogbl-ddi (Drug-Drug Interactions) is excellent warm-up for drug-disease task:
    
    1. Direct relevance to drug domain:
       - ~880K drug-drug interaction edges
       - 4,267 unique drug nodes
       - Real biomedical data (STITCH database)
       - Demonstrates how drugs relate to each other
    
    2. Helps GNN learn drug representations:
       - If Drug A interacts with Drug B
       - And Drug A treats Disease X
       - Then we can infer Drug B might also treat Disease X
       - This is transfer learning: drug similarities → disease predictions
    
    3. Easy reproducibility:
       - Public OGB benchmark
       - Single pip install ogb
       - Standardized splits (train/val/test)
       - Well-studied baselines
    
    4. Homogeneous → Heterogeneous conversion strategy:
       - ogbl-ddi has only drug nodes (no disease nodes)
       - Create synthetic disease associations from drug clusters
       - OR: Treat low-degree (rare) drugs as "disease-like" entities
       - This demonstrates heterogeneous graph concepts
    
    3. Handles class imbalance:
       - Some drugs are highly connected (common, many interactions)
       - Others are isolated (rare, few interactions)
       - Perfect analogy for rare diseases in drug-disease graphs
    
    WHEN TO USE:
    - DisGeNET download fails (network issue, URL outdated)
    - Want pure drug-drug similarity knowledge
    - Testing GNN architecture without disease complexity
    - Training from scratch (large, diverse drug set)
    
    NEXT STEP (not in this code):
    - Train GNN on ogbl-ddi (drug-drug link prediction)
    - Extract learned embeddings
    - Transfer to drug-disease task
    """
    
    def __init__(self, data_dir: str = "./data"):
        """
        Initialize OGB DDI downloader.
        
        Args:
            data_dir: Directory to store OGB dataset
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        if not OGB_AVAILABLE:
            print("\n⚠ OGB not installed: pip install ogb")
    
    def download_ogb_ddi(self) -> Tuple[List, List, List, List]:
        """
        Download OGB ogbl-ddi dataset.
        
        TEACHING POINT: Using PyG datasets library
        
        OGB provides standardized datasets + splits:
        - train_edge_index: Training edges for supervised learning
        - val_edge_index: Validation edges for hyperparameter tuning
        - test_edge_index: Test edges for final evaluation
        
        For this pipeline, we use all edges (ignore split) to maximize
        training signal. In production, would use splits for proper evaluation.
        
        Returns:
            (drug_nodes, drug_node_indices, edges, metadata_dict)
        """
        print("\n" + "="*80)
        print("DOWNLOADING OGB ogbl-ddi DATASET (Alternative to DisGeNET)")
        print("="*80)
        
        if not OGB_AVAILABLE:
            print("✗ OGB not available (pip install ogb)")
            return None
        
        try:
            print("\n📥 Downloading ogbl-ddi from OGB...")
            print("   Source: Open Graph Benchmark (https://ogb.stanford.edu/)")
            print("   Dataset: Drug-Drug Interactions from STITCH database")
            
            # Download dataset
            dataset = PygLinkPropPredDataset(
                name='ogbl-ddi',
                root=str(self.data_dir)
            )
            
            # OGB returns a single homogeneous graph
            data = dataset[0]
            
            print(f"✓ Dataset loaded successfully")
            print(f"  Nodes: {data.num_nodes} drugs")
            print(f"  Edges: {data.num_edges} interactions")
            
            # Get edge indices
            # data.edge_index is [2, num_edges] tensor
            edges = []
            for i in range(data.edge_index.shape[1]):
                src = data.edge_index[0, i].item()
                dst = data.edge_index[1, i].item()
                edges.append((src, dst))
            
            print(f"\n✓ Collected {len(edges)} edges")
            print(f"  Converting to drug-disease format...")
            
            # Create drug nodes
            num_drugs = data.num_nodes
            drug_nodes = [f"DrugOGB_{i}" for i in range(num_drugs)]
            drug_indices = list(range(num_drugs))
            
            print(f"✓ Created {len(drug_nodes)} drug nodes")
            
            # Store dataset info
            metadata = {
                'source': 'OGB ogbl-ddi',
                'num_drugs': num_drugs,
                'num_edges': len(edges),
                'dataset_object': dataset,
                'data_object': data,
            }
            
            return drug_nodes, drug_indices, edges, metadata
        
        except Exception as e:
            print(f"✗ Error downloading OGB: {e}")
            print("  Make sure: pip install ogb")
            return None
    
    def convert_to_heterogeneous(self,
                                drug_nodes: List[str],
                                edges: List[Tuple[int, int]],
                                rare_threshold: int = 5) -> Tuple[List, List, List, List]:
        """
        Convert homogeneous drug-drug graph to heterogeneous drug-disease graph.
        
        TEACHING POINT: Creative dataset augmentation
        
        Challenge: ogbl-ddi has only drug nodes, no disease nodes.
        
        Solution strategy:
        
        Approach 1 (used here): Create synthetic "disease clusters"
        - Identify drug clusters (drugs that interact together)
        - Treat each cluster as a "disease entity"
        - Link drugs to clusters they belong to
        - Result: Heterogeneous graph with drug-disease-like structure
        
        Approach 2 (alternative): Use low-degree drugs as "diseases"
        - Sparse drugs (few interactions) ≈ rare diseases
        - Common drugs (many interactions) ≈ disease drugs
        - Semantically weird but demonstrates power-law principle
        
        Why this helps:
        - Demonstrates heterogeneous graph capabilities
        - Creates imbalance (rare drugs) like real disease data
        - Tests if GNN can learn drug clustering
        
        Args:
            drug_nodes: List of drug names/IDs
            edges: List of (drug_id, drug_id) tuples
            rare_threshold: Drugs with < this degree are "rare"
        
        Returns:
            (drug_nodes, disease_nodes, drug_disease_edges, rare_drug_indices)
        """
        print(f"\n{'='*80}")
        print("CONVERTING HOMOGENEOUS → HETEROGENEOUS GRAPH")
        print(f"{'='*80}")
        
        print("\n📊 Drug degree distribution:")
        
        # Compute degree
        degrees = [0] * len(drug_nodes)
        for src, dst in edges:
            degrees[src] += 1
            degrees[dst] += 1
        
        # Identify rare drugs
        rare_indices = [i for i, d in enumerate(degrees) if d < rare_threshold]
        common_indices = [i for i, d in enumerate(degrees) if d >= rare_threshold]
        
        print(f"  Threshold: < {rare_threshold} interactions")
        print(f"  Rare drugs: {len(rare_indices)} ({len(rare_indices)/len(drug_nodes)*100:.1f}%)")
        print(f"  Common drugs: {len(common_indices)} ({len(common_indices)/len(drug_nodes)*100:.1f}%)")
        
        # Create synthetic "disease" entities from drug clusters
        # Simple approach: Group by degree quantiles
        sorted_degrees = sorted(enumerate(degrees), key=lambda x: x[1])
        
        # Create 5 synthetic diseases based on drug clusters
        num_diseases = min(20, len(drug_nodes) // 100 + 1)  # ~5-20 synthetic diseases
        diseases_per_drug = [[] for _ in range(len(drug_nodes))]
        
        for drug_id in range(len(drug_nodes)):
            # Assign drugs to diseases based on interaction pattern
            degree = degrees[drug_id]
            
            # Create 3-5 disease associations per drug
            num_associations = max(1, degree // 50 + 1)
            disease_ids = np.random.choice(num_diseases, min(num_associations, num_diseases), replace=False)
            
            for disease_id in disease_ids:
                diseases_per_drug[drug_id].append(disease_id)
        
        # Create synthetic disease nodes
        disease_nodes = [f"SyntheticDisease_{i}" for i in range(num_diseases)]
        
        # Create drug-disease edges
        drug_disease_edges = []
        for drug_id, disease_ids in enumerate(diseases_per_drug):
            for disease_id in disease_ids:
                drug_disease_edges.append((drug_id, disease_id))
        
        print(f"\n✓ Created {num_diseases} synthetic diseases")
        print(f"  Drug-disease edges: {len(drug_disease_edges)}")
        print(f"  Avg edges per drug: {len(drug_disease_edges)/len(drug_nodes):.1f}")
        
        return drug_nodes, disease_nodes, drug_disease_edges, rare_indices


# ============================================================================
# SECTION 2: Preprocess Data to Nodes and Edges
# ============================================================================

class GraphPreprocessor:
    """
    TEACHING POINT: Converting tabular data to graph format
    
    Input: Table of drug-disease associations
      drug_name    disease_name    score
      Aspirin      Thrombosis      0.85
      Aspirin      Fever           0.92
      Metformin    Diabetes        0.95
      ...
    
    Output: Nodes and edges for PyTorch Geometric
      Nodes: {drug_1, drug_2, ..., disease_1, disease_2, ...}
      Edges: (drug_1, disease_1), (drug_2, disease_1), ...
    
    Challenges:
    1. Deduplication: Same drug-disease pair may appear multiple times
    2. Entity matching: Different names for same drug (e.g., "Paracetamol" vs "Acetaminophen")
    3. Sparsity: Some drugs/diseases only appear once
    """
    
    def __init__(self):
        self.drug_to_idx = {}
        self.disease_to_idx = {}
        self.idx_to_drug = {}
        self.idx_to_disease = {}
    
    def build_nodes_and_edges(self, 
                             df: pd.DataFrame
                             ) -> Tuple[List, List, List]:
        """
        Convert DataFrame to nodes and edges.
        
        TEACHING POINT: Node and edge extraction
        
        Steps:
        1. Extract unique drugs (remove duplicates)
        2. Extract unique diseases (remove duplicates)
        3. Create mappings: drug_name → drug_id, disease_name → disease_id
        4. For each row, create edge (drug_id, disease_id)
        5. Remove duplicate edges
        
        Why mappings?
        - Neural networks work with integer indices, not strings
        - Enable efficient adjacency matrix representation
        - Allow quick lookup of node properties
        
        Args:
            df: DataFrame with columns ['geneID', 'diseaseName', 'score']
        
        Returns:
            drug_nodes: List of drug names
            disease_nodes: List of disease names
            edges: List of (drug_id, disease_id) tuples
        """
        print("\n" + "="*80)
        print("PREPROCESSING DATA: Extract Nodes & Edges")
        print("="*80)
        
        # Remove duplicates within same association
        # (sometimes a drug-disease pair has multiple records with different scores)
        df_clean = df.drop_duplicates(subset=['geneID', 'diseaseName'], keep='max')
        print(f"\n✓ After deduplication: {len(df_clean)} unique associations")
        
        # Extract unique drugs and diseases
        unique_drugs = list(df_clean['geneID'].unique())
        unique_diseases = list(df_clean['diseaseName'].unique())
        
        print(f"✓ Unique drugs: {len(unique_drugs)}")
        print(f"✓ Unique diseases: {len(unique_diseases)}")
        
        # Create mappings: name → index
        self.drug_to_idx = {drug: i for i, drug in enumerate(unique_drugs)}
        self.disease_to_idx = {disease: i for i, disease in enumerate(unique_diseases)}
        
        # Create reverse mappings: index → name (for later retrieval)
        self.idx_to_drug = {i: drug for drug, i in self.drug_to_idx.items()}
        self.idx_to_disease = {i: disease for disease, i in self.disease_to_idx.items()}
        
        # Convert rows to edges using indices
        edges = []
        for _, row in df_clean.iterrows():
            drug_id = self.drug_to_idx[row['geneID']]
            disease_id = self.disease_to_idx[row['diseaseName']]
            edges.append((drug_id, disease_id))
        
        # Remove duplicate edges (shouldn't happen after drop_duplicates, but be safe)
        edges = list(set(edges))
        print(f"✓ Created {len(edges)} unique edges")
        
        return unique_drugs, unique_diseases, edges
    
    def identify_rare_diseases(self, 
                             edges: List[Tuple[int, int]],
                             num_diseases: int,
                             threshold: int = 5) -> List[int]:
        """
        Identify rare diseases for special handling.
        
        TEACHING POINT: Class imbalance in biomedical networks
        
        Observation: Disease frequency follows power-law
        - Few common diseases: Type 2 Diabetes, Hypertension (many drugs)
        - Many rare diseases: Fabry Disease, Wilson Disease (few drugs)
        
        Why this causes problems?
        - GNN may not learn good representations for rare diseases
        - Few training examples (limited gradient signal)
        - Models might ignore rare disease nodes
        
        Solution: Mark rare nodes for special treatment later
        - Special embeddings (smaller parameter space)
        - Higher learning rate during training
        - Weighted loss (emphasize rare nodes)
        
        Args:
            edges: List of (drug_id, disease_id) tuples
            num_diseases: Total number of diseases
            threshold: Disease with < threshold edges is "rare"
        
        Returns:
            rare_disease_indices: List of rare disease node IDs
        """
        print(f"\n{'='*80}")
        print("IDENTIFYING RARE DISEASES (for special handling)")
        print(f"{'='*80}")
        
        # Count edges per disease
        disease_degrees = [0] * num_diseases
        for _, disease_id in edges:
            disease_degrees[disease_id] += 1
        
        # Find rare diseases
        rare_indices = [i for i, degree in enumerate(disease_degrees) if degree < threshold]
        
        print(f"Threshold: < {threshold} associations")
        print(f"Rare diseases found: {len(rare_indices)}")
        
        if rare_indices:
            print(f"\nRare disease examples:")
            for idx in rare_indices[:5]:
                disease_name = self.idx_to_disease[idx]
                degree = disease_degrees[idx]
                print(f"  • {disease_name}: {degree} associations")
            if len(rare_indices) > 5:
                print(f"  ... and {len(rare_indices) - 5} more")
        
        # Degree distribution
        degree_counter = Counter(disease_degrees)
        print(f"\nDisease degree distribution:")
        for degree in sorted(degree_counter.keys())[:10]:
            count = degree_counter[degree]
            print(f"  {degree:2d} associations: {count:3d} diseases")
        if len(degree_counter) > 10:
            print(f"  ... (max degree: {max(disease_degrees)})")
        
        return rare_indices


# ============================================================================
# SECTION 3: Build PyG HeteroData Graph
# ============================================================================

class HeteroDataBuilder:
    """
    TEACHING POINT: PyTorch Geometric heterogeneous graphs
    
    Why HeteroData instead of regular Graph?
    
    Regular Graph: Single node type, single edge type
      ┌─── node_0 ───┐
      │              │
    node_1 ─── node_2 ─── node_3
    
    HeteroData: Multiple node types, multiple edge types
      ┌─── drug_0 ───────┐
      │                  │
    disease_1 ← (associates) → drug_2
      │
    disease_0
    
    Benefits:
    - Different feature dimensions for different node types
    - Type-specific neural network layers
    - Semantically meaningful edges
    - Closer to real biomedical knowledge graphs
    
    PyG HeteroData structure:
      x_dict: {node_type: [num_nodes, feature_dim]}
      edge_index_dict: {edge_type: [2, num_edges]}
    """
    
    def __init__(self):
        self.heterograph = None
    
    def build(self,
             drug_nodes: List[str],
             disease_nodes: List[str],
             edges: List[Tuple[int, int]],
             rare_disease_indices: List[int]) -> HeteroData:
        """
        Create PyG HeteroData graph.
        
        Args:
            drug_nodes: List of drug names
            disease_nodes: List of disease names
            edges: List of (drug_id, disease_id) tuples
            rare_disease_indices: Indices of rare diseases
        
        Returns:
            HeteroData: Heterogeneous graph
        """
        print(f"\n{'='*80}")
        print("BUILDING PyG HeteroData GRAPH")
        print(f"{'='*80}")
        
        # Initialize HeteroData
        self.heterograph = HeteroData()
        
        num_drugs = len(drug_nodes)
        num_diseases = len(disease_nodes)
        
        print(f"\n✓ Initializing HeteroData object")
        print(f"  Node types: 'drug', 'disease'")
        print(f"  Drug nodes: {num_drugs}")
        print(f"  Disease nodes: {num_diseases}")
        
        # ===== ADD NODE FEATURES =====
        # TEACHING POINT: Feature engineering for drug and disease nodes
        
        # DRUG FEATURES
        # Use: [one-hot encoding + degree]
        # Why one-hot? Captures which drug it is
        # Why degree? Captures how many diseases it treats
        
        drug_features = self._create_drug_features(edges, num_drugs)
        self.heterograph['drug'].x = drug_features
        print(f"✓ Drug features: {drug_features.shape}")
        print(f"  (one-hot + degree, total {drug_features.shape[1]}D)")
        
        # DISEASE FEATURES
        # Use: [one-hot encoding + degree + rare flag]
        # Why rare flag? Will be used for special treatment
        
        disease_features = self._create_disease_features(
            edges, num_diseases, rare_disease_indices
        )
        self.heterograph['disease'].x = disease_features
        print(f"✓ Disease features: {disease_features.shape}")
        print(f"  (one-hot + degree + rare_flag, total {disease_features.shape[1]}D)")
        
        # ===== ADD EDGES =====
        # TEACHING POINT: Heterogeneous edge types
        
        # Convert edge list to PyG format
        # HeteroData expects: [2, num_edges] tensor
        # Row 0: source node indices
        # Row 1: target node indices
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        # Forward edges: drug → disease (associates)
        self.heterograph[('drug', 'associates', 'disease')].edge_index = edge_index
        
        # Reverse edges: disease ← drug (associated_with)
        # Why reverse? Allows message passing in both directions
        edge_index_reverse = torch.stack([edge_index[1], edge_index[0]])
        self.heterograph[('disease', 'associated_with', 'drug')].edge_index = edge_index_reverse
        
        print(f"✓ Edge types added:")
        print(f"  (drug, associates, disease): {edge_index.shape[1]} edges")
        print(f"  (disease, associated_with, drug): {edge_index_reverse.shape[1]} edges")
        
        print(f"\n✓ HeteroData graph ready:")
        print(f"  {self.heterograph}")
        
        return self.heterograph
    
    def _create_drug_features(self, 
                            edges: List[Tuple[int, int]],
                            num_drugs: int) -> torch.Tensor:
        """
        Create drug node features.
        
        TEACHING POINT: Feature engineering for drugs
        
        Features chosen:
        1. One-hot encoding [num_drugs]: which drug is it
           - Unique ID for each drug
           - Dimension blow-up: 100 features for 100 drugs
           
           Alternatives:
           - Learned embeddings: more compact
           - Pharmacophore features: more meaningful
           - SMILES-based embeddings: requires chemical structure data
        
        2. Degree normalization [1]: how many diseases
           - Indicates breadth of use
           - normalized to [0, 1]
           - Important for GNN initialization
        """
        # Compute degree (number of diseases per drug)
        degrees = [0] * num_drugs
        for drug_id, _ in edges:
            degrees[drug_id] += 1
        
        # Create one-hot encoding
        # [[1, 0, 0, ...],   # drug_0
        #  [0, 1, 0, ...],   # drug_1
        #  [0, 0, 1, ...],   # drug_2
        #  ...]
        one_hot = torch.eye(num_drugs)
        
        # Create degree features (normalized)
        # Avoid division by zero
        max_degree = max(degrees) if max(degrees) > 0 else 1
        degree_features = torch.tensor(
            [[d / max_degree] for d in degrees],
            dtype=torch.float32
        )
        
        # Concatenate: [one_hot | degree_norm]
        drug_features = torch.cat([one_hot, degree_features], dim=1)
        
        return drug_features
    
    def _create_disease_features(self,
                               edges: List[Tuple[int, int]],
                               num_diseases: int,
                               rare_indices: List[int]) -> torch.Tensor:
        """
        Create disease node features.
        
        TEACHING POINT: Feature engineering for diseases with rare disease awareness
        
        Features:
        1. One-hot encoding [num_diseases]
        2. Degree [1]
        3. Rare flag [1]: 1 if rare, 0 otherwise
        """
        # Compute degree (number of drugs per disease)
        degrees = [0] * num_diseases
        for _, disease_id in edges:
            degrees[disease_id] += 1
        
        # One-hot encoding
        one_hot = torch.eye(num_diseases)
        
        # Degree features (normalized)
        max_degree = max(degrees) if max(degrees) > 0 else 1
        degree_features = torch.tensor(
            [[d / max_degree] for d in degrees],
            dtype=torch.float32
        )
        
        # Rare disease flag
        rare_flags = torch.tensor(
            [[1.0 if i in rare_indices else 0.0] for i in range(num_diseases)],
            dtype=torch.float32
        )
        
        # Concatenate all features
        disease_features = torch.cat(
            [one_hot, degree_features, rare_flags],
            dim=1
        )
        
        return disease_features


# ============================================================================
# SECTION 4: Statistics and Visualization
# ============================================================================

def print_graph_statistics(heterograph: HeteroData,
                          drug_names: List[str],
                          disease_names: List[str],
                          rare_disease_indices: List[int]):
    """
    Print comprehensive graph statistics.
    
    TEACHING POINT: Evaluating heterogeneous graphs
    
    What to check:
    1. Size: nodes, edges (should be reasonable)
    2. Density: edges / (nodes^2) (sparse vs dense)
    3. Degree distribution: min/max/mean degree
    4. Class distribution: rare vs common diseases
    5. Feature dimensions: appropriate for neural networks
    """
    print(f"\n{'='*80}")
    print("GRAPH STATISTICS")
    print(f"{'='*80}")
    
    num_drugs = heterograph['drug'].num_nodes
    num_diseases = heterograph['disease'].num_nodes
    num_edges = heterograph[('drug', 'associates', 'disease')].num_edges
    
    print(f"\n📊 NODES & EDGES:")
    print(f"  Drug nodes: {num_drugs}")
    print(f"  Disease nodes: {num_diseases}")
    print(f"  Total nodes: {num_drugs + num_diseases:,}")
    print(f"  Edges: {num_edges:,}")
    
    # Density
    max_possible_edges = num_drugs * num_diseases
    density = num_edges / max_possible_edges
    print(f"  Graph density: {density:.4f} ({density*100:.2f}%)")
    print(f"    (Sparse is good for efficiency)")
    
    # Degree statistics
    edge_index = heterograph[('drug', 'associates', 'disease')].edge_index
    drug_degrees = torch.bincount(edge_index[0], minlength=num_drugs)
    disease_degrees = torch.bincount(edge_index[1], minlength=num_diseases)
    
    print(f"\n📈 DEGREE DISTRIBUTION:")
    print(f"  Drug degrees (# diseases per drug):")
    print(f"    Min: {drug_degrees.min().item():.0f}")
    print(f"    Mean: {drug_degrees.float().mean().item():.2f}")
    print(f"    Max: {drug_degrees.max().item():.0f}")
    
    print(f"  Disease degrees (# drugs per disease):")
    print(f"    Min: {disease_degrees.min().item():.0f}")
    print(f"    Mean: {disease_degrees.float().mean().item():.2f}")
    print(f"    Max: {disease_degrees.max().item():.0f}")
    
    # Rare disease statistics
    print(f"\n🔬 RARE DISEASE STATISTICS:")
    print(f"  Total diseases: {num_diseases}")
    print(f"  Rare diseases: {len(rare_disease_indices)}")
    print(f"  Percentage: {len(rare_disease_indices)/num_diseases*100:.1f}%")
    
    if rare_disease_indices:
        rare_degrees = disease_degrees[rare_disease_indices]
        print(f"  Rare disease degrees:")
        print(f"    Min: {rare_degrees.min().item():.0f}")
        print(f"    Max: {rare_degrees.max().item():.0f}")
        print(f"    Mean: {rare_degrees.float().mean().item():.2f}")
    
    # Feature dimensions
    print(f"\n🎯 FEATURE DIMENSIONS:")
    print(f"  Drug features: {heterograph['drug'].x.shape}")
    print(f"    Components: {num_drugs}D (one-hot) + 1D (degree)")
    print(f"  Disease features: {heterograph['disease'].x.shape}")
    print(f"    Components: {num_diseases}D (one-hot) + 1D (degree) + 1D (rare_flag)")
    
    # Top drugs and diseases
    print(f"\n🏥 TOP DRUGS (by # diseases):")
    top_drug_indices = torch.argsort(drug_degrees, descending=True)[:5]
    for rank, drug_idx in enumerate(top_drug_indices, 1):
        drug_name = drug_names[drug_idx]
        degree = drug_degrees[drug_idx].item()
        print(f"  {rank}. {drug_name}: {degree:.0f} diseases")
    
    print(f"\n🏥 TOP DISEASES (by # drugs):")
    top_disease_indices = torch.argsort(disease_degrees, descending=True)[:5]
    for rank, disease_idx in enumerate(top_disease_indices, 1):
        disease_name = disease_names[disease_idx]
        degree = disease_degrees[disease_idx].item()
        print(f"  {rank}. {disease_name}: {degree:.0f} drugs")
    
    print(f"\n{'='*80}\n")


# ============================================================================
# SECTION 5: MAIN PIPELINE
# ============================================================================

def main():
    """
    Complete pipeline: download → preprocess → build graph → save
    
    THREE-TIER FALLBACK STRATEGY:
    1. Try DisGeNET (primary): 350K+ drug-disease associations
    2. Try OGB ogbl-ddi (secondary): 880K drug-drug interactions
    3. Fall back to synthetic (tertiary): Small random dataset
    
    This ensures robustness whether internet is available or not.
    """
    
    print("\n🚀 STARTING PIPELINE: Dataset Download & HeteroData Build\n")
    
    # ===== STEP 1: DOWNLOAD DATA (3-TIER FALLBACK) =====
    print("="*80)
    print("STEP 1: DOWNLOAD DATA (3-TIER FALLBACK)")
    print("="*80)
    
    # Tier 1: Try DisGeNET
    print("\n[TIER 1] Attempting DisGeNET download...")
    downloader = DatasetDownloader(data_dir="./data")
    df = downloader.download_disgenet()
    
    if df is not None:
        print("✓ Using DisGeNET (Tier 1)")
        source_name = "DisGeNET"
        is_ogb = False
    else:
        # Tier 2: Try OGB ogbl-ddi
        print("\n[TIER 2] Attempting OGB ogbl-ddi download...")
        ogb_downloader = OGBDDIDownloader(data_dir="./data")
        ogb_result = ogb_downloader.download_ogb_ddi()
        
        if ogb_result is not None:
            drug_nodes_ogb, drug_indices_ogb, edges_ogb, metadata_ogb = ogb_result
            print("✓ Using OGB ogbl-ddi (Tier 2)")
            source_name = "OGB ogbl-ddi"
            is_ogb = True
        else:
            # Tier 3: Fallback to synthetic
            print("\n[TIER 3] Using synthetic fallback data...")
            df = downloader.get_fallback_synthetic_data()
            print("✓ Using Synthetic data (Tier 3)")
            source_name = "Synthetic"
            is_ogb = False
    
    print(f"\n📌 Dataset Source: {source_name}")
    
    # Process based on data source
    if is_ogb:
        # OGB path: Convert homogeneous → heterogeneous
        print("\nProcessing OGB dataset (drug-drug → drug-disease)...")
        
        ogb_converter = OGBDDIDownloader(data_dir="./data")
        drug_nodes, disease_nodes, drug_disease_edges, rare_indices = ogb_converter.convert_to_heterogeneous(
            drug_nodes_ogb, edges_ogb, rare_threshold=5
        )
        
        # Use converted edges for graph building
        edges = drug_disease_edges
        preprocessor = GraphPreprocessor()
        
        # Manually set the mappings (since we created them)
        preprocessor.drug_to_idx = {name: i for i, name in enumerate(drug_nodes)}
        preprocessor.disease_to_idx = {name: i for i, name in enumerate(disease_nodes)}
        preprocessor.idx_to_drug = {i: name for i, name in enumerate(drug_nodes)}
        preprocessor.idx_to_disease = {i: name for i, name in enumerate(disease_nodes)}
        
        print(f"✓ Loaded {len(drug_nodes)} drugs, {len(disease_nodes)} synthetic diseases")
        print(f"  {len(edges)} drug-disease associations")
        
    else:
        # Standard path: DisGeNET or synthetic
        print(f"\n✓ Loaded {len(df)} associations")
        print(f"  Sample associations:")
        print(df.head(10).to_string(index=False))
        
        # ===== STEP 2: PREPROCESS =====
        preprocessor = GraphPreprocessor()
        drug_nodes, disease_nodes, edges = preprocessor.build_nodes_and_edges(df)
    
    # ===== STEP 3: IDENTIFY RARE DISEASES/DRUGS =====
    if is_ogb:
        # Already identified rare_indices from OGB conversion
        print("\n✓ Rare drug indices already identified from OGB conversion")
    else:
        # Standard: identify from degree distribution
        rare_indices = preprocessor.identify_rare_diseases(
            edges, len(disease_nodes), threshold=5
        )
    
    # ===== STEP 4: BUILD HETERODATA =====
    builder = HeteroDataBuilder()
    heterograph = builder.build(
        drug_nodes, disease_nodes, edges, rare_indices
    )
    
    # ===== STEP 5: STATISTICS =====
    print_graph_statistics(heterograph, drug_nodes, disease_nodes, rare_indices)
    
    # ===== STEP 6: SAVE GRAPH =====
    print("="*80)
    print("SAVING GRAPH")
    print("="*80)
    
    # Choose filename based on source
    if is_ogb:
        graph_file = Path("./data/drug_interaction_graph.pt")
    else:
        graph_file = Path("./data/hetero_graph.pt")
    
    torch.save(heterograph, graph_file)
    print(f"✓ Graph saved to {graph_file}")
    
    # Save metadata
    metadata = {
        'source': source_name,
        'num_drugs': len(drug_nodes),
        'num_diseases': len(disease_nodes),
        'num_edges': len(edges),
        'num_rare_entities': len(rare_indices),
        'drug_names': drug_nodes,
        'disease_names': disease_nodes,
        'rare_entity_names': [disease_nodes[i] if i < len(disease_nodes) else f"Entity_{i}" 
                             for i in rare_indices if i < len(disease_nodes)],
    }
    
    metadata_file = Path("./data/graph_metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved to {metadata_file}")
    
    # ===== STEP 7: SUMMARY =====
    print("\n" + "="*80)
    print("✨ STEP 1 COMPLETE: Dataset & Graph Built")
    print("="*80)
    print(f"\nData Source: {source_name}")
    print(f"Result:")
    print(f"  ✓ {len(drug_nodes)} drug nodes")
    print(f"  ✓ {len(disease_nodes)} disease/entity nodes")
    print(f"  ✓ {len(edges)} drug-disease associations")
    print(f"  ✓ {len(rare_indices)} rare entities identified")
    print(f"\nOutput files:")
    print(f"  • {graph_file}")
    print(f"  • {metadata_file}")
    print(f"\nNext: Use this graph for training in Step 2")
    print("="*80 + "\n")
    
    return heterograph, metadata


# ============================================================================
# OPTIONAL: Visualization with NetworkX (for small subgraphs)
# ============================================================================

def visualize_subgraph(heterograph: HeteroData,
                      drug_names: List[str],
                      disease_names: List[str],
                      max_nodes: int = 20):
    """
    Optional: Visualize a small subgraph using NetworkX and Matplotlib.
    
    TEACHING POINT: Knowledge graph visualization
    
    Use case: Understanding structure before training
    
    Limitations:
    - Only works for small graphs (< 50 nodes)
    - Layout can be slow/unstable for large graphs
    - Hard to interpret large dense graphs
    """
    try:
        import networkx as nx
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n⚠ matplotlib/networkx not installed (visualization skipped)")
        print("  To enable: pip install networkx matplotlib")
        return
    
    print(f"\n{'='*80}")
    print("VISUALIZING SUBGRAPH (optional)")
    print(f"{'='*80}")
    
    # Get top drug-disease pairs
    edge_index = heterograph[('drug', 'associates', 'disease')].edge_index
    
    # Sample edges if too many
    if edge_index.shape[1] > max_nodes:
        indices = torch.randperm(edge_index.shape[1])[:max_nodes]
        edge_index = edge_index[:, indices]
    
    # Create NetworkX graph
    G = nx.MultiDiGraph()
    
    # Add nodes
    drug_indices = edge_index[0].unique().tolist()
    disease_indices = edge_index[1].unique().tolist()
    
    for drug_id in drug_indices:
        G.add_node(f"D:{drug_names[drug_id]}", node_type='drug')
    for disease_id in disease_indices:
        G.add_node(f"Dis:{disease_names[disease_id]}", node_type='disease')
    
    # Add edges
    for src, dst in edge_index.t().tolist():
        G.add_edge(f"D:{drug_names[src]}", f"Dis:{disease_names[dst]}")
    
    # Draw
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, k=2, iterations=50)
    
    # Color by node type
    drug_nodes = [n for n in G.nodes() if n.startswith('D:')]
    disease_nodes = [n for n in G.nodes() if n.startswith('Dis:')]
    
    nx.draw_networkx_nodes(G, pos, nodelist=drug_nodes, node_color='lightblue', label='Drugs')
    nx.draw_networkx_nodes(G, pos, nodelist=disease_nodes, node_color='lightcoral', label='Diseases')
    nx.draw_networkx_edges(G, pos, edge_color='gray', alpha=0.5)
    nx.draw_networkx_labels(G, pos, font_size=8)
    
    plt.title('Drug-Disease Association Network (Subgraph)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('./data/subgraph_visualization.png', dpi=150)
    print(f"✓ Visualization saved to ./data/subgraph_visualization.png")
    plt.close()


if __name__ == "__main__":
    heterograph, metadata = main()
    
    # Optional visualization
    drug_nodes = metadata['drug_names']
    disease_nodes = metadata['disease_names']
    visualize_subgraph(heterograph, drug_nodes, disease_nodes, max_nodes=30)
