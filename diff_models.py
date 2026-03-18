import math
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F


def Conv1d_with_init(in_channels, out_channels, kernel_size, device):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size).to(device)
    nn.init.kaiming_normal_(layer.weight)

    return layer

def get_torch_trans(device,heads=8, layers=1, channels=64,dim_feedforward=256):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=channels, nhead=heads, dim_feedforward=dim_feedforward, activation="gelu"
    ).to(device)
    return nn.TransformerEncoder(encoder_layer, num_layers=layers)
class DiffusionEmbedding(nn.Module):
    def __init__(self, num_steps, embedding_dim=128, projection_dim=None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer(
            "embedding",
            self._build_embedding(num_steps, embedding_dim / 2),
            persistent=False,
        )
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step):
        x = self.embedding[diffusion_step]
        x = self.projection1(x)
        x = F.silu(x)
        x = self.projection2(x)
        x = F.silu(x)
        return x

    def _build_embedding(self, num_steps, dim=64):
        steps = torch.arange(num_steps).unsqueeze(1)  # (T,1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)  # (1,dim)
        table = steps * frequencies  # (T,dim)
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)  # (T,dim*2)
        return table


class ResNet(nn.Module):
    def __init__(self, config, input_dim,pred_len, device):
        super().__init__()
        self.device = device
        self.channels = config["channels"]
        self.pred_len = pred_len
        self.input_embedding_dim = 24
        self.tod_embedding_dim = 24
        self.dow_embedding_dim = 24
        self.adaptive_embedding_dim = 80
        self.steps_per_day= 288
        self.model_dim = (
                self.input_embedding_dim
                + self.tod_embedding_dim
                + self.dow_embedding_dim
                + self.adaptive_embedding_dim
        )
        self.diffusion_embedding = DiffusionEmbedding(num_steps=config["num_steps"],
                                                      embedding_dim=config["diffusion_embedding_dim"], )


        self.input_projection_x = Conv1d_with_init(1, self.channels, 1, self.device)
        self.input_proj = nn.Linear(1, self.input_embedding_dim)
        if self.input_embedding_dim > 0:
            self.tod_embedding = nn.Embedding(self.steps_per_day, self.tod_embedding_dim)
        if self.input_embedding_dim > 0:
            self.dow_embedding = nn.Embedding(7, self.dow_embedding_dim)

        if self.input_embedding_dim > 0:
            self.adaptive_embedding = nn.init.xavier_uniform_(
                nn.Parameter(torch.empty(12, 307, self.adaptive_embedding_dim))
            )

        self.output_projection1 = Conv1d_with_init(self.channels, self.channels, 1, self.device)
        self.output_projection2 = Conv1d_with_init(self.channels, 1, 1, self.device)
        nn.init.zeros_(self.output_projection2.weight)

        self.residual_layers = nn.ModuleList(
            [
                ResidualBlock(config, device)
                for _ in range(config["layers"])
            ]
        )

    def forward(self, x, cond_info, diffusion_step):

        batch_size = x.shape[0]
        x = x.permute(0, 2, 1, 3)
        B, N, K, L = x.shape
        x = x.reshape(B, N, K * L)
        x = self.input_projection_x(x)
        x = F.relu(x)
        x = x.reshape(B, self.channels, K, L)


        cond_info = cond_info.permute(0,3,1,2)
        if self.tod_embedding_dim > 0:
            tod = cond_info[..., 1]
        if self.dow_embedding_dim > 0:
            dow = cond_info[..., 2]
        cond_info = cond_info[..., :1]

        cond_info = self.input_proj(cond_info)  # (batch_size, in_steps, num_nodes, input_embedding_dim)
        features = [cond_info]
        if self.tod_embedding_dim > 0:
            tod_emb = self.tod_embedding(
                (tod * self.steps_per_day).long()
            )  # (batch_size, in_steps, num_nodes, tod_embedding_dim)
            features.append(tod_emb)
        if self.dow_embedding_dim > 0:
            dow_emb = self.dow_embedding(
                dow.long()
            )  # (batch_size, in_steps, num_nodes, dow_embedding_dim)
            features.append(dow_emb)
        if self.adaptive_embedding_dim > 0:
            adp_emb = self.adaptive_embedding.expand(
                size=(batch_size, *self.adaptive_embedding.shape)
            )
            features.append(adp_emb)
        cond_info = torch.cat(features, dim=-1)  # (batch_size, in_steps, num_nodes, model_dim)

        cond_info = cond_info.permute(0, 3, 2, 1)

        diffusion_emb = self.diffusion_embedding(diffusion_step)

        skip = []
        for layer in self.residual_layers:
            x, skip_connection = layer(x, cond_info, diffusion_emb)
            skip.append(skip_connection)

        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))
        x = x.reshape(B, self.channels, K * self.pred_len)
        x = self.output_projection1(x)  # (B,channel,L*K)
        x = F.relu(x)
        x = self.output_projection2(x)  # (B,1,K*L)
        x = x.reshape(B, K, 1,self.pred_len)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        self.channels = config['channels']

        self.diffusion_projection = nn.Linear(config["diffusion_embedding_dim"], self.channels)

        self.mid_projection = Conv1d_with_init(self.channels, 2 * self.channels, 1,device=device)
        self.output_projection = Conv1d_with_init(self.channels, 2 * self.channels, 1,device=device)

        self.time_layer = get_torch_trans(device=device,heads=config['nheads'], layers=config['num_encoder_layers'], channels=self.channels,dim_feedforward=config['dim_feedforward'])
        self.feature_layer = get_torch_trans(device=device,heads=config['nheads'], layers=config['num_encoder_layers'], channels=self.channels,dim_feedforward=config['dim_feedforward'])


    def forward_time(self, y, base_shape):
        B, channel, K, L = base_shape
        y = y.reshape(B, channel, K, L).permute(0, 2, 1, 3).reshape(B * K, channel, L)

        y = self.time_layer(y.permute(2, 0, 1)).permute(1, 2, 0)

        y = y.reshape(B, K, channel, L).permute(0, 2, 1, 3).reshape(B, channel, K * L)
        return y

    def forward_feature(self, y, base_shape):
        B, channel, K, L = base_shape
        y = y.reshape(B, channel, K, L).permute(0, 3, 1, 2).reshape(B * L, channel, K)
        y = self.feature_layer(y.permute(2, 0, 1)).permute(1, 2, 0)

        y = y.reshape(B, L, channel, K).permute(0, 2, 3, 1).reshape(B, channel, K * L)
        return y

    def forward(self, cond_info, x,diffusion_emb):
        B, channel, K, L = x.shape
        base_shape = x.shape
        x = x.reshape(B, channel, K * L)

        diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(-1)  # (B,channel,1)
        y = x + diffusion_emb

        y = self.forward_time(y, base_shape)
        y = self.forward_feature(y, base_shape)  # (B,channel,K*L)
        y = self.mid_projection(y)  # (B,2*channel,K*L)

        cond_info = cond_info.reshape(B, channel, K * L)
        cond_info = self.mid_projection(cond_info)  # (B,2*channel,K*L)
        y = y + cond_info

        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)  # (B,channel,K*L)
        y = self.output_projection(y)

        residual, skip = torch.chunk(y, 2, dim=1)
        x = x.reshape(base_shape)
        residual = residual.reshape(base_shape)
        skip = skip.reshape(base_shape)
        return (x + residual) / math.sqrt(2.0), skip