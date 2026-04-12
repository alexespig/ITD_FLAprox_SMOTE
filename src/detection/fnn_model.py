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

class FederatedFNNModel:
    def __init__(self, model, device, lr=1e-4):
        self.model = model.to(device)
        self.device = device
        # Nutze den gleichen Focal Loss wie beim Transformer
        self.criterion = FocalLoss(alpha=torch.tensor([0.01, 0.99]).to(device), gamma=3.0)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def get_parameters(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def set_parameters(self, weights):
        self.model.load_state_dict({k: v.to(self.device) for k, v in weights.items()})

    def train(self, train_loader, epochs):
        self.model.train()
        for epoch in range(epochs):
            for batch in train_loader:
                x, y = batch['x'].to(self.device), batch['y'].to(self.device)
                
                # WICHTIG: FNN erwartet (Batch, Features), nicht (Batch, Tage, Features)
                # Wir flatten die Tage: (Batch, Tage * Features)
                x = x.view(x.size(0), -1) 
                
                self.optimizer.zero_grad()
                out = self.model(x)
                loss = self.criterion(out, y)
                loss.backward()
                self.optimizer.step()

    def evaluate(self, data_loader):
        self.model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for batch in data_loader:
                x, y = batch['x'].to(self.device), batch['y'].to(self.device)
                x = x.view(x.size(0), -1)
                out = self.model(x)
                preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                targets.extend(y.cpu().numpy())
        return compute_metrics(np.array(targets), np.array(preds))
    
class FederatedFNNModelProx:
    def __init__(self, model, device, lr=1e-3):
        self.model = model.to(device)
        self.device = device
        # Using the same FocalLoss as the Transformer for a fair comparison
        self.criterion = FocalLoss(
            alpha=torch.tensor([0.2, 0.8]).to(device), # change from 0.01/0.99 to 0.1/0.9 then 
            gamma=2.0) # change from 3.0 to 2.0
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def get_parameters(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def set_parameters(self, weights):
        self.model.load_state_dict({k: v.to(self.device) for k, v in weights.items()})

    def train(self, train_loader, epochs, global_weights=None, mu=0.001, log_epochs=False):
        self.model.train()
        
        # Prepare server weights for the proximal term calculation
        if global_weights is not None and mu > 0.0:
            global_params = {k: v.to(self.device) for k, v in global_weights.items()}
        else:
            global_params = None
            
        epoch_logs = [] if log_epochs else None

        for epoch in range(epochs):
            epoch_loss = 0.0
            all_preds, all_targets = [], []
            for batch in train_loader:
                x, y = batch['x'].to(self.device), batch['y'].to(self.device)
                
                # Flatten (Batch, 5, 20) -> (Batch, 100)
                x = x.view(x.size(0), -1) 
                
                self.optimizer.zero_grad()
                out = self.model(x)
                
                # 1. Base Loss
                loss = self.criterion(out, y)

                # 2. FedProx Proximal Term
                # If mu is 0, this loop is ignored, turning Prox into Avg automatically
                if global_params is not None:
                    prox_term = 0.0
                    for name, param in self.model.named_parameters():
                        prox_term += torch.norm(param - global_params[name]) ** 2
                    loss += (mu / 2.0) * prox_term

                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                all_preds.extend(torch.argmax(out, dim=1).detach().cpu().numpy())
                all_targets.extend(y.detach().cpu().numpy())

            avg_loss = epoch_loss / len(train_loader)
            metrics = compute_metrics(np.array(all_targets), np.array(all_preds))
            
            if log_epochs:
                epoch_logs.append({"epoch": epoch + 1, "loss": avg_loss, "metrics": metrics})
        
        return epoch_logs

    def evaluate(self, data_loader):
        self.model.eval()
        preds, targets = [], []
        total_loss = 0.0
        with torch.no_grad():
            for batch in data_loader:
                x, y = batch['x'].to(self.device), batch['y'].to(self.device)
                x = x.view(x.size(0), -1)
                out = self.model(x)

                # 2. Loss berechnen
                loss = self.criterion(out, y)
                total_loss += loss.item()

                preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                targets.extend(y.cpu().numpy())
        
        metrics = compute_metrics(np.array(targets), np.array(preds))
        avg_loss = total_loss / len(data_loader)
        return avg_loss, metrics 
    
    def get_all_probs(self, dataloader):
        self.model.eval()
        all_probs = []
        all_labels = []
        device = next(self.model.parameters()).device
        
        with torch.no_grad():
            for batch in dataloader:
                x, y = batch['x'].to(device), batch['y'].to(device)
                # Falls FNN, x flachklopfen falls nötig (wie in deiner evaluate)
                if hasattr(self, "mode") and self.mode == "ffn":
                    x = x.view(x.size(0), -1)
                
                outputs = self.model(x)
                # Wir nehmen die Wahrscheinlichkeit für Klasse 1 (Insider)
                probs = torch.softmax(outputs, dim=1)[:, 1]
                
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                
        return np.array(all_labels), np.array(all_probs)

# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=100):
#         super().__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         self.register_buffer("pe", pe.unsqueeze(0))

#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]

# class TransformerPaper_days(nn.Module):
#     def __init__(self, input_dim, model_dim=64, num_heads=4, num_classes=2, max_seq_len=15):
#         super().__init__()
#         self.input_fc = nn.Linear(input_dim, model_dim)
#         self.cls_token = nn.Parameter(torch.randn(1, 1, model_dim) * 0.02)
#         self.pos_encoder = PositionalEncoding(model_dim, max_len=max_seq_len + 1)
        
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=model_dim, nhead=num_heads, batch_first=True, norm_first=True
#         )
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
#         self.classifier = FNN(model_dim, model_dim // 2, num_classes)

#     def forward(self, x, padding_mask=None):
#         # batch_size = x.size(0)
#         # x = self.input_fc(x)
        
#         # cls_tokens = self.cls_token.expand(batch_size, -1, -1)
#         # x = torch.cat((cls_tokens, x), dim=1)
        
#         # x = self.pos_encoder(x)
#         # x = self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        
#         # return self.classifier(x[:, 0])
#         batch_size = x.size(0)
#         x = self.input_fc(x)
        
#         # add CLS token
#         cls_tokens = self.cls_token.expand(batch_size, -1, -1)
#         x = torch.cat((cls_tokens, x), dim=1)  # seq_len + 1
        
#         x = self.pos_encoder(x)
        
#         # fix mask
#         if padding_mask is not None:
#             cls_mask = torch.zeros((padding_mask.size(0), 1), dtype=torch.bool, device=padding_mask.device)
#             padding_mask = torch.cat([cls_mask, padding_mask], dim=1)
        
#         x = self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        
#         return self.classifier(x[:, 0])



# class FederatedTransformerModel:
#     def __init__(self, model, device, lr=1e-4, weight_decay=1e-5):
#         self.model = model.to(device)
#         self.device = device

#         self.criterion = FocalLoss(
#             alpha=torch.tensor([0.01, 0.99]).to(device),
#             gamma=3.0
#         )

#         self.optimizer = torch.optim.Adam(
#             self.model.parameters(),
#             lr=lr,
#             weight_decay=weight_decay
#         )

#     def get_parameters(self):
#         """
#         Return a *deep copy* of model parameters
#         """
#         return {
#             k: v.detach().cpu().clone()
#             for k, v in self.model.state_dict().items()
#         }

#     def set_parameters(self, weights):
#         """
#         Load parameters into the model
#         """
#         state_dict = {
#             k: v.to(self.device)
#             for k, v in weights.items()
#         }
#         self.model.load_state_dict(state_dict)

#     def train(self, train_loader, epochs):
#         """
#         Local client training
#         """
#         self.model.train()
#         log_msg = ""
#         for epoch in range(epochs):
#             epoch_loss = 0.0
#             all_preds = []
#             all_targets = []
#             log_msg 
#             for batch in train_loader:
#                 x = batch['x'].to(self.device)
#                 y = batch['y'].to(self.device)
#                 mask = batch['padding_mask'].to(self.device)

#                 self.optimizer.zero_grad()
#                 out = self.model(x, padding_mask=mask)
#                 loss = self.criterion(out, y)
#                 loss.backward()
#                 self.optimizer.step()

#                 # bookkeeping
#                 epoch_loss += loss.item()
#                 preds = torch.argmax(out, dim=1)
#                 #probs = torch.softmax(out, dim=1)
#                 #preds = (probs[:, 1] > 0.8).long() # Consistent with evaluation

#                 all_preds.extend(preds.detach().cpu().numpy())
#                 all_targets.extend(y.detach().cpu().numpy())

#             # compute metrics
#             avg_loss = epoch_loss / len(train_loader)
#             metrics = compute_metrics( np.array(all_targets),np.array(all_preds))
#             print(f"[Epoch {epoch+1}/{epochs}]")
#             for metric in metrics:
#                 print(f"{metric}: {metrics[metric]}")
            
#             if epoch == epochs - 1:
#                 label_dist = Counter(all_targets)
#                 log_msg = f" | Label dist: {dict(label_dist)}"
#         print(log_msg)



#     def evaluate(self, data_loader):
#         """
#         Evaluation (no gradients)
#         """
#         self.model.eval()
#         preds, targets = [], []

#         with torch.no_grad():
#             for batch in data_loader:
#                 x = batch['x'].to(self.device)
#                 y = batch['y'].to(self.device)
#                 mask = batch['padding_mask'].to(self.device)

#                 out = self.model(x, padding_mask=mask)
#                 preds.extend(torch.argmax(out, dim=1).cpu().numpy())
#                 targets.extend(y.cpu().numpy())

#         metrics = compute_metrics( np.array(targets),np.array(preds))
#         for metric in metrics:
#             print(f"{metric}: {metrics[metric]}")
#         return metrics
   
# class FederatedTransformerModelProx:
#     def __init__(self, model, device, lr=1e-4, weight_decay=1e-5):
#         self.model = model.to(device)
#         self.device = device

#         self.criterion = FocalLoss(
#             alpha=torch.tensor([0.01, 0.99]).to(device),
#             gamma=3.0
#         )

#         self.optimizer = torch.optim.Adam(
#             self.model.parameters(),
#             lr=lr,
#             weight_decay=weight_decay
#         )

#     def get_parameters(self):
#         """
#         Return a *deep copy* of model parameters
#         """
#         return {
#             k: v.detach().cpu().clone()
#             for k, v in self.model.state_dict().items()
#         }

#     def set_parameters(self, weights):
#         """
#         Load parameters into the model
#         """
#         state_dict = {
#             k: v.to(self.device)
#             for k, v in weights.items()
#         }
#         self.model.load_state_dict(state_dict)

#     def train(self, train_loader, epochs, global_weights=None, mu=0.001, log_epochs=False):
#         """
#         Local client training (FedAvg or FedProx)
#         """
#         self.model.train()

#         # Prepare global (server) parameters if FedProx is enabled
#         if global_weights is not None and mu > 0.0:
#             global_params = {
#                 k: v.to(self.device)
#                 for k, v in global_weights.items()
#             }
#         else:
#             global_params = None
#         epoch_logs = [] if log_epochs else None

#         for epoch in range(epochs):
#             epoch_loss = 0.0
#             all_preds, all_targets = [], []

#             for batch in train_loader:
#                 x = batch['x'].to(self.device)
#                 y = batch['y'].to(self.device)
#                 mask = batch['padding_mask'].to(self.device)

#                 self.optimizer.zero_grad()
#                 out = self.model(x, padding_mask=mask)

#                 # ----- base loss -----
#                 loss = self.criterion(out, y)

#                 # ----- FedProx proximal term -----
#                 if global_params is not None:
#                     prox_term = 0.0
#                     for name, param in self.model.named_parameters():
#                         prox_term += torch.norm(
#                             param - global_params[name]
#                         ) ** 2
#                     loss += (mu / 2.0) * prox_term
#                 # --------------------------------

#                 loss.backward()
#                 self.optimizer.step()

#                 # bookkeeping
#                 epoch_loss += loss.item()
#                 preds = torch.argmax(out, dim=1)

#                 all_preds.extend(preds.detach().cpu().numpy())
#                 all_targets.extend(y.detach().cpu().numpy())

#             avg_loss = epoch_loss / len(train_loader)
#             metrics = compute_metrics(
#                 np.array(all_targets),
#                 np.array(all_preds)
#             )
#             if log_epochs:
#                 epoch_logs.append({
#                     "epoch": epoch + 1,
#                     "loss": avg_loss,
#                     "metrics": metrics
#                 })
#             print(f"[Epoch {epoch+1}/{epochs}]")
#             for metric in metrics:
#                 print(f"{metric}: {metrics[metric]}")

#         label_dist = Counter(all_targets)
#         print(f"Label dist: {dict(label_dist)}")
#         return epoch_logs





#     def evaluate(self, data_loader):
#         """
#         Evaluation (no gradients)
#         """
#         self.model.eval()
#         preds, targets = [], []
#         total_loss = 0.0
#         with torch.no_grad():
#             for batch in data_loader:
#                 x = batch['x'].to(self.device)
#                 y = batch['y'].to(self.device)
#                 mask = batch['padding_mask'].to(self.device)

#                 out = self.model(x, padding_mask=mask)
#                 preds.extend(torch.argmax(out, dim=1).cpu().numpy())
#                 targets.extend(y.cpu().numpy())

#         metrics = compute_metrics( np.array(targets),np.array(preds))
#         avg_loss = total_loss/len(data_loader)
        
#         for metric in metrics:
#             print(f"{metric}: {metrics[metric]}")
#         return avg_loss, metrics