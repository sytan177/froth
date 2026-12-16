import torch
from torch_geometric.nn import GraphConv, GATv2Conv

class GCN_inner(torch.nn.Module):
    def __init__(self, in_channels, hidden_layers, out_channels, heads, concat, dropout):
        super(GCN_inner, self).__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_layers, heads=heads,
                               concat=concat, dropout=dropout, add_self_loops=False, residual=False)
        gat_out = hidden_layers * heads if concat else hidden_layers
        self.bn1 = torch.nn.BatchNorm1d(gat_out)
        self.conv2 = GraphConv(gat_out, out_channels, aggr='mean')
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x

class GCN_inner_old(torch.nn.Module):
    def __init__(self, in_channels, hidden_layers, out_channels, heads, concat, dropout):
        super(GCN_inner_old, self).__init__()
        self.conv1 = GraphConv(in_channels, hidden_layers, aggr='mean')
        self.bn1 = torch.nn.BatchNorm1d(hidden_layers)
        self.conv2 = GATv2Conv(hidden_layers, out_channels, heads=heads,
                               concat=False, dropout=dropout, add_self_loops=False, residual=False)
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x


class GCN_inner_image(torch.nn.Module):
    def __init__(self, in_channels, hidden_layers, out_channels, heads, dropout, concat=False):
        super().__init__()
        self.lin1 = GATv2Conv(in_channels, hidden_layers, heads=heads, concat=concat,
                              dropout=dropout, add_self_loops=False, residual=False)
        lin1_out = hidden_layers * heads if concat else hidden_layers
        self.norm1 = torch.nn.LayerNorm(lin1_out)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = GraphConv(lin1_out, hidden_layers, aggr='mean')
        self.lin_out = torch.nn.Linear(hidden_layers, out_channels)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.lin1(x, edge_index)
        x = self.dropout(torch.relu(self.norm1(x)))
        x = torch.nn.functional.elu(self.conv2(x, edge_index))
        return self.lin_out(x)
