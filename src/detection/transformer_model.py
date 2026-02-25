import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from sklearn.metrics import f1_score
import numpy as np
from collections import Counter
from util.explore_extracted_features import compute_metrics
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        targets = targets.view(-1, 1)
        log_pt = log_probs.gather(1, targets).squeeze(1)
        pt = probs.gather(1, targets).squeeze(1)

        if self.alpha is not None:
            alpha_t = self.alpha[targets.squeeze(1)]
            log_pt = alpha_t * log_pt

        loss = -((1 - pt) ** self.gamma) * log_pt
        return loss.mean() if self.reduction == "mean" else loss.sum()

class FNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(FNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        return self.net(x)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerPaper_days(nn.Module):
    def __init__(self, input_dim, model_dim=64, num_heads=4, num_classes=2, max_seq_len=15):
        super().__init__()
        self.input_fc = nn.Linear(input_dim, model_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, model_dim) * 0.02)
        self.pos_encoder = PositionalEncoding(model_dim, max_len=max_seq_len + 1)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, nhead=num_heads, batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.classifier = FNN(model_dim, model_dim // 2, num_classes)

    def forward(self, x, padding_mask=None):

        batch_size = x.size(0)
        x = self.input_fc(x)
        
        # add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # seq_len + 1
        
        x = self.pos_encoder(x)
        
        # fix mask
        if padding_mask is not None:
            cls_mask = torch.zeros((padding_mask.size(0), 1), dtype=torch.bool, device=padding_mask.device)
            padding_mask = torch.cat([cls_mask, padding_mask], dim=1)
        
        x = self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        
        return self.classifier(x[:, 0])

   
class FederatedTransformerModelProx:
    def __init__(self, model, device, lr=1e-4, weight_decay=1e-5, personalized=False):
        self.model = model.to(device)
        self.device = device
        self.personalized = personalized
        # self.criterion = FocalLoss(
        #     alpha=torch.tensor([0.01, 0.99]).to(device),
        #     gamma=3.0
        # )
        self.criterion = None
        self.gamma = 3.0

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

    def get_parameters(self):
        """
        Return a *deep copy* of model parameters
        """
        return {
            k: v.detach().cpu().clone()
            for k, v in self.model.state_dict().items()
        }

    def set_parameters(self, weights):
        """
        Load parameters into the model
        """
        state_dict = {
            k: v.to(self.device)
            for k, v in weights.items()
        }
        self.model.load_state_dict(state_dict)

    def train(self, train_loader, epochs, global_weights=None, mu=0.001, log_epochs=False):
        """
        Local client training (FedAvg or FedProx)
        """
        def is_personalized_param(name: str) -> bool:
            return name.startswith("classifier")
        all_labels = []

        for batch in train_loader:
            all_labels.extend(batch["y"].cpu().numpy())

        label_counts = Counter(all_labels)
        total_samples = sum(label_counts.values())

        num_classes = 2
        alpha_values = []

        for c in range(num_classes):
            count = label_counts.get(c, 1)  # avoid division by zero
            alpha_c = total_samples / (num_classes * count)
            alpha_values.append(alpha_c)

        alpha_tensor = torch.tensor(alpha_values, dtype=torch.float32).to(self.device)

        print(f"Adaptive Focal Alpha: {alpha_tensor}")
        print(f"Label distribution: {label_counts}")

        self.criterion = FocalLoss(
            alpha=alpha_tensor,
            gamma=self.gamma
        )

        self.model.train()

        # Prepare global (server) parameters if FedProx is enabled
        if global_weights is not None and mu > 0.0:
            global_params = {
                k: v.to(self.device)
                for k, v in global_weights.items()
            }
        else:
            global_params = None
        epoch_logs = [] if log_epochs else None

        for epoch in range(epochs):
            epoch_loss = 0.0
            all_preds, all_targets = [], []

            for batch in train_loader:
                x = batch['x'].to(self.device)
                y = batch['y'].to(self.device)
                mask = batch['padding_mask'].to(self.device)

                self.optimizer.zero_grad()
                out = self.model(x, padding_mask=mask)

                # ----- base loss -----
                loss = self.criterion(out, y)

                # ----- FedProx proximal term -----
                if global_params is not None:
                    prox_term = 0.0
                    for name, param in self.model.named_parameters():
                        if self.personalized and is_personalized_param(name):
                            continue
                        prox_term += torch.norm(param - global_weights[name].to(self.device)) ** 2
                    loss = loss +(mu / 2.0) * prox_term
                # --------------------------------

                loss.backward()
                self.optimizer.step()

                # bookkeeping
                epoch_loss += loss.item()
                preds = torch.argmax(out, dim=1)

                all_preds.extend(preds.detach().cpu().numpy())
                all_targets.extend(y.detach().cpu().numpy())

            avg_loss = epoch_loss / len(train_loader)
            metrics = compute_metrics(
                np.array(all_targets),
                np.array(all_preds)
            )
            if log_epochs:
                epoch_logs.append({
                    "epoch": epoch + 1,
                    "loss": avg_loss,
                    "metrics": metrics
                })
            print(f"[Epoch {epoch+1}/{epochs}]")
            for metric in metrics:
                print(f"{metric}: {metrics[metric]}")

        label_dist = Counter(all_targets)
        print(f"Label dist: {dict(label_dist)}")
        return epoch_logs



    def evaluate(self, data_loader):
        """
        Evaluation (no gradients)
        """
        self.model.eval()
        preds, targets = [], []
        total_loss = 0.0
        with torch.no_grad():
            for batch in data_loader:
                x = batch['x'].to(self.device)
                y = batch['y'].to(self.device)
                mask = batch['padding_mask'].to(self.device)

                out = self.model(x, padding_mask=mask)
                preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                targets.extend(y.cpu().numpy())

        metrics = compute_metrics( np.array(targets),np.array(preds))
        avg_loss = total_loss/len(data_loader)
        
        for metric in metrics:
            print(f"{metric}: {metrics[metric]}")
        return avg_loss, metrics