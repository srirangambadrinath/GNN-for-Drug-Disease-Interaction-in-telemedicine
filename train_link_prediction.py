import torch
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero
from torch_geometric.utils import negative_sampling
import torch.nn.functional as F

# Load data and model
hetero_data = torch.load('data/drug_ddi_graph.pt', weights_only=False)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
hetero_data = hetero_data.to(device)

class GNNEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)
        return x

model = GNNEncoder(in_channels=hetero_data['drug'].x.shape[1], hidden_channels=256)
model = to_hetero(model, hetero_data.metadata(), aggr='mean')
model = model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

edge_type = ('drug', 'interacts_with', 'drug')

for epoch in range(1, 101):
    model.train()
    optimizer.zero_grad()

    # Get node embeddings
    emb = model(hetero_data.x_dict, hetero_data.edge_index_dict)

    # Positive edges from train split
    pos_edge_index = hetero_data[edge_type].train_pos_edge_index
    pos_src_emb = emb['drug'][pos_edge_index[0]]
    pos_dst_emb = emb['drug'][pos_edge_index[1]]
    pos_score = (pos_src_emb * pos_dst_emb).sum(dim=-1)

    # Generate negatives (same count as positives)
    neg_edge_index = negative_sampling(
        edge_index=hetero_data[edge_type].edge_index,
        num_nodes=hetero_data['drug'].num_nodes,
        num_neg_samples=pos_edge_index.size(1),
        method='sparse'
    )
    neg_src_emb = emb['drug'][neg_edge_index[0]]
    neg_dst_emb = emb['drug'][neg_edge_index[1]]
    neg_score = (neg_src_emb * neg_dst_emb).sum(dim=-1)

    # Loss: BCE on concatenated scores/labels
    scores = torch.cat([pos_score, neg_score], dim=0)
    labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)], dim=0)
    loss = F.binary_cross_entropy_with_logits(scores, labels)

    loss.backward()
    optimizer.step()

    print(f'Epoch: {epoch:03d}, Loss: {loss.item():.4f}')
