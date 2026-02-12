import torch
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero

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

model = GNNEncoder(in_channels=hetero_data['drug'].x.shape[1] if 'x' in hetero_data['drug'] else 128,
                   hidden_channels=256)
model = to_hetero(model, hetero_data.metadata(), aggr='mean')
model = model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
print('Model and optimizer initialized successfully.')
