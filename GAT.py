import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
import math


import torch
import torch.nn as nn
from torch_geometric.nn import GATConv

class GATLayer(nn.Module):
    def __init__(self, in_channels, out_channels, heads=1):
        super(GATLayer, self).__init__()
        self.gat_conv = GATConv(in_channels, out_channels, heads=heads)
        self.expand = nn.Linear(out_channels * heads, out_channels * heads * 2)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x, edge_index):
        # Apply GAT convolution
        x = self.gat_conv(x, edge_index)
        x_expanded = self.expand(x)
        x_expanded = self.dropout(x_expanded)
        residual, skip = torch.chunk(x_expanded, 2, dim=-1)
        return residual, skip


class GAT(nn.Module):
    def __init__(self, config, num_nodes, num_time_steps, hidden_dim, output_dim, heads):
        super(GAT, self).__init__()
        self.num_nodes = num_nodes
        self.num_time_steps = num_time_steps
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



        self.gat_layers = nn.ModuleList([
            GATLayer(in_channels=num_nodes if i == 0 else hidden_dim * heads,  # Adjust input channels for first layer
                     out_channels=hidden_dim ,
                     heads=heads)
            for i in range(config["diffusion"]["GTA_layers"])
        ]).to(self.device)

        # 定义最终的线性层
        self.fc = nn.Linear(hidden_dim * config["diffusion"]["GAT_heads"], output_dim).to(self.device)

    def forward(self, x):
        B, N, K, L = x.shape
        x = x.reshape(B ,N * K, L).permute(0, 2, 1).to(self.device)
        batch_size = x.size(0)
        output = torch.zeros(batch_size, self.num_time_steps, self.output_dim).to(self.device)

        # 计算邻接矩阵
        adj = self.compute_adjacency_matrices(x, threshold=0.9, device=self.device)

        for b in range(batch_size):
            x_batch = x[b]  # 每个 batch 的形状: (num_nodes, num_time_steps)
            edge_index = self.adj_to_edge_index(adj[b]).to(self.device)  # 得到 edge_index

            # 初始化用于存储跳跃连接的列表
            skip_connections = []
            # 通过所有的 GAT 层，收集每层的跳跃连接
            for layer in self.gat_layers:
                x_batch, skip = layer(x_batch, edge_index)
                skip_connections.append(skip)

            # 将所有的跳跃连接累积后平均
            x_batch = torch.sum(torch.stack(skip_connections), dim=0) / math.sqrt(len(self.gat_layers))

            # 通过线性层得到最终输出
            x_batch = self.fc(x_batch)
            output[b] = x_batch

        # 调整输出形状，保持和输入一致
        return output.permute(0, 2, 1)

    def adj_to_edge_index(self, adj):
        edge_indices = torch.nonzero(adj, as_tuple=False).t()  # Shape (2, num_edges)

        return edge_indices  # .permute(1, 0)

    def compute_adjacency_matrices(self, batch_data, threshold=0.9, device='cuda:0'):
        batch_size, num_features, num_time_steps = batch_data.shape
        batch_data = batch_data.to(device)
        adj_matrices = torch.zeros((batch_size, num_features, num_features), device=device)

        for b in range(batch_size):
            sub_data = batch_data[b]

            cos_sim = torch.nn.functional.cosine_similarity(sub_data[:, None, :], sub_data[None, :, :], dim=-1)

            adj_matrix = (cos_sim > threshold).float()

            adj_matrices[b] = torch.max(adj_matrix, adj_matrix.T)

        return adj_matrices