import torch
from torch_geometric.data import HeteroData

hetero_data = torch.load('data/drug_ddi_graph.pt', weights_only=False)
print("Loaded HeteroData:")
print(hetero_data)

# Show what splits we actually have
if hasattr(hetero_data, 'edge_index_dict'):
    print("Edge types:", list(hetero_data.edge_index_dict.keys()))

edge_type = ('drug', 'interacts_with', 'drug')
if hasattr(hetero_data, 'edge_index_dict') and edge_type in hetero_data.edge_index_dict:
    print("Full edge_index shape:", hetero_data[edge_type].edge_index.shape)

# Check for OGB-style split attributes
for attr in [
    'train_pos_edge_index', 'val_pos_edge_index', 'test_pos_edge_index',
    'train_neg_edge_index', 'val_neg_edge_index', 'test_neg_edge_index']:
    if hasattr(hetero_data[edge_type], attr):
        print(f"{attr} shape:", getattr(hetero_data[edge_type], attr).shape)
    elif attr in hetero_data:
        print(f"Global {attr} shape:", hetero_data[attr].shape)
