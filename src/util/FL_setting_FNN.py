import torch
import numpy as np
import copy
import random
from imblearn.over_sampling import SMOTE
from torch.utils.data import Dataset,Subset, DataLoader
import matplotlib.pyplot as plt
import os
from sklearn.metrics import precision_recall_curve

    
class Server_fedprox():
    def __init__(self,  num_client, num_rounds, epochs, model,balance=False, mu=0):
        self.num_client = num_client
        self.num_rounds = num_rounds
        self.epochs = epochs
        self.model = model
        self.mu = mu 
        self.history = {
            "server": {
                "rounds": []  # list of dicts (one per round)
            },
            "clients": {
                client_id: {
                    "rounds": []  # list of rounds, each containing epoch logs
                }
                for client_id in range(self.num_client)
            }
        }

        self.server_weights = self.model.get_parameters()
        self.balance = balance

        self.client_weights = [copy.deepcopy(self.server_weights) for _ in range(num_client)]

        self.client_ids = list(range(num_client))
    
    def train_server(self, train_set, val_set):
        for rnd in range(self.num_rounds):
            print(f"\n=== Starting Round {rnd} ===")
            log_epochs = (rnd == 0 or rnd == self.num_rounds - 1)

            self.train_each_client(train_set, val_set, log_epochs)
            self.update_server_parameter()

            # Broadcast updated server weights back to clients
            self.client_weights = [
                copy.deepcopy(self.server_weights)
                for _ in range(self.num_client)
            ]
            self.model.set_parameters(self.server_weights)
            val_loss, val_metrics = self.model.evaluate(val_set)
            self.history["server"]["rounds"].append({
                "round": rnd,
                "loss": val_loss,
                "metrics": val_metrics
            })
            print(f"Round {rnd} validation loss: {val_loss:.4f}, metrics: {val_metrics}")

    def train_each_client(self, client_loaders, val_set, log_epochs=False):
        def set_seed(seed: int):
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            random.seed(seed)
        def is_personalized_param(name: str) -> bool:
            return name.startswith("classifier")

        # Train each client
        for client_id in range(self.num_client):
            print(f"Training client {client_id}")
            set_seed(5 + client_id)
            epoch_logs, self.client_weights[client_id] = self.train_model(
                self.client_weights[client_id],
                self.server_weights,
                client_loaders[client_id],
                self.epochs,
                val_set,
                balance=self.balance,
                log_epochs=True  
            )
            self.history["clients"][client_id]["rounds"].append(epoch_logs)


        # Update server weights using FedAvg
        self.update_server_parameter()
        # Broadcast updated server weights to clients
        if getattr(self.model, "personalized", False):
            # Only update shared parameters, keep personalized layers
            for client_id in range(self.num_client):
                for key in self.server_weights:
                    if is_personalized_param(key):
                        continue  # skip client-specific head
                    self.client_weights[client_id][key] = copy.deepcopy(self.server_weights[key])
        else:
            # classic broadcast
            self.client_weights = [copy.deepcopy(self.server_weights) for _ in range(self.num_client)]

        
    def train_model(self, weights,server_weights, train_set, epochs, val_set, balance,log_epochs):
        """
        Local client training
        """
        def apply_local_smote(dataloader, random_state=42):
            """
            Takes a client DataLoader (Subset) and returns a new DataLoader
            with synthetic minority samples generated via FLY-SMOTE.
            """
            X_list, y_list = [], []
            for batch in dataloader:
                X_list.append(batch["x"].cpu().numpy())
                y_list.append(batch["y"].cpu().numpy())

            X = np.concatenate(X_list, axis=0)
            y = np.concatenate(y_list, axis=0)

            # Check if we have enough samples for SMOTE
            if len(np.unique(y)) < 2: 
                return dataloader # Not enough classes to apply SMOTE, return original dataloader
            
            # Einheitliche Ziel-Ratio für beide Modelle
            target_ratio = 0.05

            # Aktuelle Verteilung prüfen
            count_0 = np.sum(y == 0)
            count_1 = np.sum(y == 1)
            current_ratio = count_1 / count_0
    

            if current_ratio >= target_ratio:
                print(f"Skipping SMOTE: Ratio ist bereits {current_ratio:.4f} (Ziel: {target_ratio})")
                X_res, y_res = X, y
            else:
                print(f"Applying SMOTE: Hebe Ratio von {current_ratio:.4f} auf {target_ratio}")
                if len(X.shape) == 3:
                    # Transformer Pfad (3D -> 2D -> SMOTE -> 3D)
                    num_samples, seq_len, feat_dim = X.shape
                    X_flat = X.reshape(num_samples, seq_len * feat_dim)
                    
                    sm = SMOTE(sampling_strategy=target_ratio, random_state=random_state)
                    X_res_flat, y_res = sm.fit_resample(X_flat, y)
                    
                    X_res = X_res_flat.reshape(-1, seq_len, feat_dim)
                else:
                    # FNN Pfad (bereits 2D)
                    sm = SMOTE(sampling_strategy=target_ratio, random_state=random_state)
                    X_res, y_res = sm.fit_resample(X, y)

            synthetic_dataset = SyntheticDataset(X_res, y_res)
            
            return DataLoader(
                synthetic_dataset, 
                batch_size=dataloader.batch_size, 
                shuffle=True
            )

        local_model = copy.deepcopy(self.model)

        local_model.set_parameters(weights)
        balanced_loader = train_set
        if balance:
            balanced_loader = apply_local_smote(train_set)
        epoch_logs = local_model.train(balanced_loader, epochs, global_weights=self.server_weights, mu=self.mu, log_epochs=log_epochs)
        #_,_ = local_model.evaluate(val_set)
        return (epoch_logs, local_model.get_parameters())



    def update_server_parameter(self):
        """
        Federated averaging (FedAvg) with optional personalization.
        Shared layers are averaged, personalized layers are kept local.
        """
        def is_personalized_param(name: str) -> bool:
            return name.startswith("classifier")
        new_weights = {}

        # Use the first client as a template
        first_client_weights = self.client_weights[0]

        for key in first_client_weights:
            # Skip personalized parameters if personalization is enabled
            if getattr(self.model, "personalized", False) and is_personalized_param(key):
                # Keep the server version as-is (do not average)
                new_weights[key] = copy.deepcopy(self.server_weights[key])
                continue

            # Average across clients for shared layers
            avg_param = first_client_weights[key].clone()
            for i in range(1, self.num_client):
                avg_param += self.client_weights[i][key]
            avg_param /= self.num_client

            new_weights[key] = avg_param

        self.server_weights = new_weights

    def plot_training(self, model_name="server", save_path="./plots"):

        os.makedirs(save_path, exist_ok=True)

        base_name = (
            f"fedprox_mu_{self.mu}"
            f"_clients_{self.num_client}"
            f"_rounds_{self.num_rounds}"
            f"_epochs_{self.epochs}"
        )

        plt.figure(figsize=(10, 6))

        if model_name == "server":
            print("Plotting server metrics across rounds...")
            rounds_data = self.history["server"]["rounds"]
            print(f"Server history: {rounds_data}")
            if len(rounds_data) == 0:
                print("No validation history available.")
                return

            rounds = list(range(1, len(rounds_data) + 1))

            first_metrics = rounds_data[0]["metrics"]
            metric_names = [
                k for k, v in first_metrics.items()
                if k != "confusion_matrix"
            ]

            plt.figure(figsize=(10, 6))

            for metric_name in metric_names:
                values = [
                    r["metrics"].get(metric_name)
                    for r in rounds_data
                ]
                print(f"Metric '{metric_name}' values across rounds: {values}")
                plt.plot(rounds, values, marker='o', label=metric_name)

                # Print value at each point
                for x, y in zip(rounds, values):
                    if not np.isnan(y):
                        plt.text(x, y, f"{y:.4f}", fontsize=8)

            plt.xlabel("Communication Round")
            plt.ylabel("Metric Value")
            plt.title("Server Validation Metrics Across Rounds")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()

            filename = os.path.join(save_path, f"{base_name}_server_metrics.png")
            # plt.savefig(filename)
            # plt.close()

            # print(f"Server metrics plot saved to: {filename}")



        elif model_name.startswith("client_"):
            client_id = int(model_name.split("_")[1])
            rounds = self.history["clients"][client_id]["rounds"]

            continuous_losses = []
            for r in rounds:
                for epoch_log in r:
                    continuous_losses.append(epoch_log["loss"])

            plt.plot(range(1, len(continuous_losses)+1), continuous_losses)
            plt.xlabel("Epoch (continuous across rounds)")
            plt.ylabel("Loss")
            plt.title(f"Client {client_id} Continuous Training Loss")

            filename = os.path.join(
                save_path,
                f"{base_name}_client_{client_id}.png"
            )

        elif model_name == "all_clients":
            for client_id in range(self.num_client):
                rounds = self.history["clients"][client_id]["rounds"]
                continuous_losses = []
                for r in rounds:
                    for epoch_log in r:
                        continuous_losses.append(epoch_log["loss"])

                plt.plot(continuous_losses, label=f"Client {client_id}")

            plt.xlabel("Epoch (continuous)")
            plt.ylabel("Loss")
            plt.title("All Clients Continuous Training")
            plt.legend()

            filename = os.path.join(save_path, f"{base_name}_all_clients.png")

        else:
            raise ValueError("Invalid model_name")

        plt.grid()
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()

        print(f"Plot saved to: {filename}")

    def test_all_models(self, test_set):
        """
        Test all client models and the server model
        """
        print("\n=== Testing Server Model ===")
        self.model.set_parameters(self.server_weights)
        _, server_metrics = self.model.evaluate(test_set)
        print("Server:", server_metrics)

        y_true, y_probs = self.model.get_all_probs(test_set)
        
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
        beta = 1.5
        f_beta = (1 + beta**2) * (precisions * recalls) / ((beta**2 * precisions) + recalls + 1e-8)
        
        best_idx = np.argmax(f_beta)
        best_thresh = thresholds[best_idx]
        
        print("\n" + "="*50)
        print(f"SUGGESTED OPTIMAL THRESHOLD: {best_thresh:.4f}")
        print(f"Max F-{beta} Score: {f_beta[best_idx]:.4f}")
        print("="*50 + "\n")
        # ------------------------------------------


        client_results = []

        for i, client_weight in enumerate(self.client_weights):
            print(f"\nTesting Client {i}")
            self.model.set_parameters(client_weight)
            _, metrics  = self.model.evaluate(test_set)
            print(f"Client {i} ->",metrics)
 
            client_results.append(metrics)

        return {"server": server_metrics, "clients": client_results}

    
class SyntheticDataset(Dataset):
    """
    Wraps features and labels into a Dataset compatible with your model
    """
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            "x": self.X[idx],
            "y": self.y[idx],
            "padding_mask": torch.zeros(self.X[idx].shape[0], dtype=torch.bool)
        }