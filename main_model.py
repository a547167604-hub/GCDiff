import numpy as np
import torch
import torch.nn as nn
from diff_models import ResNet
from GAT import GAT
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F


class CSDI_Forecasting(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        self.device = device
        config_diff = config["diffusion"]

        self.input_dim = config_diff["input_dim"]
        self.diffmodel = ResNet(config_diff, self.input_dim, config["args"]["pred_len"],self.device)
        self.GAT = GAT(config=config,num_nodes=config_diff["input_dim"], num_time_steps= config["args"]["pred_len"],hidden_dim=config["args"]["batch_size"], output_dim=config_diff["input_dim"], heads=config_diff["GAT_heads"])

        # parameters for diffusion models
        self.num_steps = config_diff["num_steps"]
        self.beta = np.linspace(
            config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
        ) ** 2

        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1).unsqueeze(1).unsqueeze(1)

        self.criterion = nn.L1Loss()


    def calc_loss(self, data_y, data_x):
        B, N, K, L = data_y.shape
        t = torch.randint(0, self.num_steps, [B]).to(self.device)  # 将 t 移动到 GPU

        current_alpha = self.alpha_torch[t]  # (B,1,1)
        noise = torch.randn_like(data_y).to(self.device)  # 将噪声移动到 GPU
        noisy_data = (current_alpha ** 0.5) * data_y + (1.0 - current_alpha) ** 0.5 * noise

        predicted_G = self.GAT(noisy_data)
        predicted_G = predicted_G.reshape(B , N, K, L)
        predicted_T = self.diffmodel(predicted_G, data_x, t)


        return predicted_T

    def impute(self, data_y, side_info):
        current_sample_T = torch.randn_like(data_y).to(self.device)

        for t in range(self.num_steps - 1, -1, -1):
            t_tensor = torch.tensor([t]).to(self.device)  # 将时间步 t 移动到GPU
            predicted_G = self.GAT(current_sample_T)
            predicted_T = self.diffmodel(predicted_G, side_info, t_tensor)
            current_sample_T = predicted_T

            if t > 0:
                noise = torch.randn_like(current_sample_T).to(self.device)
                sigma = ((1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]) ** 0.5
                current_sample_T += sigma * noise

        return current_sample_T.detach()

    def process_data(self, x_batch, y_batch):
        data_x = x_batch
        data_y = y_batch

        data_x = data_x.permute(0, 2, 3, 1)
        data_y = data_y.permute(0, 2, 3, 1)

        return (
            data_x,
            data_y
        )

    def forward(self, x_batch, y_batch):
        (
            data_x,
            data_y
        ) = self.process_data(x_batch, y_batch)

        predicted_T = self.calc_loss(data_y, data_x)

        return predicted_T,data_y

    def evaluate(self, x_batch, y_batch):
        (
            data_x,
            data_y
        ) = self.process_data(x_batch, y_batch)

        with torch.no_grad():
            generation = self.impute(data_y, data_x)

        return generation, data_y


