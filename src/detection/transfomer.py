import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from detection.transformer_model import TransformerPaper_days, FNN, FocalLoss, FederatedTransformerModelProx
from detection.insider_threat_dataset import InsiderThreatDataset, split_transformer_dataset_among_clients_user_level
from detection.splits import stratified_user_split
from util.explore_extracted_features import compute_metrics
from util.FL_setting import Server_fedprox
device = "cuda" if torch.cuda.is_available() else "cpu"
import random
import argparse
def is_scalar(x):
    return np.isscalar(x)
def print_client_label_distributions(client_train_loaders):
    for client_id, loader in enumerate(client_train_loaders):
        label_counter = Counter()

        for batch in loader:
            y = batch["y"]
            label_counter.update(y.cpu().numpy().tolist())

        total = sum(label_counter.values())
        dist = {k: f"{v} ({v/total:.2%})" for k, v in label_counter.items()}

        print(f"Client {client_id} label distribution:")
        print(dist)
        print("-" * 40)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)

def plot_server_all_metrics(history, name_file):

    print("Plotting the results from the server")

    rounds_data = history["server"]["rounds"]

    if len(rounds_data) == 0:
        print("No server history available.")
        return

    rounds = list(range(1, len(rounds_data) + 1))
    print("rounds:", rounds)

    plt.figure(figsize=(10, 6))

    # ---- Extract metric names from first round ----
    metric_names = rounds_data[0]["metrics"].keys()


    # ---- Plot each metric ----
    for metric_name in metric_names:
        values = [
            r["metrics"].get(metric_name, np.nan)
            for r in rounds_data
        ]
        plt.plot(rounds, values, marker='o', label=metric_name)

    plt.xlabel("Communication Round")
    plt.ylabel("Value")
    plt.title("Server Metrics + Loss Across Rounds")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(name_file)
    plt.close()

    print(f"Saved plot to {name_file}")

def plot_all_clients(history, name_prefix):
    """
    Plots all clients' first and last round metrics in one figure for comparison.
    """
    num_clients = len(history["clients"])
    for client_id in range(num_clients):
        plot_client_all_metrics(history, client_id, name_prefix)

def plot_server_all_metrics(history, name_file):
    print("Plotting the results from the server")
    rounds = [r["round"] for r in history["server"]["rounds"]]
    print("rounds:", rounds)
    plt.figure(figsize=(10, 6))
    
    metric_names = [k for k, v in history["server"].items() if is_scalar(v) and k != "rounds"]

    # Plot each scalar metric across rounds
    for metric_name in metric_names:
        values = [
            r["metrics"].get(metric_name, np.nan)  # use NaN if missing in a round
            for r in history["server"]["rounds"]
        ]
        plt.plot(range(1, len(rounds)+1), values, marker='o', label=metric_name)

    plt.xlabel("Communication Round")
    plt.ylabel("Value")
    plt.title("Server Metrics + Loss Across Rounds")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(name_file)
    plt.close()

    

def plot_server_vs_client_results(results, client_id=0, title="Server vs Client Metrics", file_name=None):
    """
    Plots the test metrics from the server and a specific client for comparison.
    
    Parameters:
    - results: output of server.test_all_models(test_loader)
        Should be a dict: {"server": {...}, "clients": [{...}, ...]}
    - client_id: int, which client to compare (default 0)
    - title: str, plot title
    - file_name: str or None, if provided, saves the plot to this file
    """
    server_metrics = results["server"]
    client_metrics = results["clients"][client_id]

    # Only plot scalar metrics
    def is_scalar(x):
        return np.isscalar(x)

    metric_names = [k for k, v in server_metrics.items() if is_scalar(v)]

    x = np.arange(len(metric_names))  # x-axis positions

    server_values = [server_metrics[k] for k in metric_names]
    client_values = [client_metrics[k] for k in metric_names]

    width = 0.35  # width of the bars

    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, server_values, width, label='Server')
    plt.bar(x + width/2, client_values, width, label=f'Client {client_id}')

    plt.xticks(x, metric_names, rotation=45)
    plt.ylabel("Metric Value")
    plt.title(title)
    plt.ylim(0, 1.05)  # useful if metrics are in [0,1]
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()

    if file_name:
        plt.savefig(file_name)
        plt.close()
    else:
        plt.show()
    
    print("Plot Confusion Matrix for server")
    cm_server = server_metrics.get("confusion_matrix")
    if cm_server is not None:
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_server, annot=True, fmt='d', cmap='Blues')
        plt.title(f"Server Confusion Matrix")
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        cm_file = file_name.replace(".png", "_server_cm.png") if file_name else "server_confusion_matrix.png"
        plt.savefig(cm_file)
        plt.close()
    print("Plot Confusion Matrix for client")
    cm_client = client_metrics.get("confusion_matrix")
    if cm_client is not None:
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_client, annot=True, fmt='d', cmap='Blues')
        plt.title(f"Client {client_id} Confusion Matrix")
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        cm_file = file_name.replace(".png", f"_client{client_id}_cm.png") if file_name else f"client{client_id}_confusion_matrix.png"
        plt.savefig(cm_file)
        plt.close()




if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="Federated Learning for Insider Threat Detection")
    argparser.add_argument("--num_clients", type=int, default=5, help="Number of federated clients")
    argparser.add_argument("--num_rounds", type=int, default=10, help="Number of communication rounds")
    argparser.add_argument("--epochs", type=int, default=3, help="Number of local epochs per round")
    argparser.add_argument("--mu", type=float, default=0, help="FedProx proximal term weight (0 for no FedProx)")
    argparser.add_argument("--balanced", type=int, default=0, help="Whether to apply SMOTE balancing (1 for yes, 0 for no)")
    if argparser.parse_args().balanced not in [0, 1]:
        raise ValueError("Argument --balanced must be 0 (no balancing) or 1 (apply SMOTE)")
    

    args = argparser.parse_args()
    MODE = "transformer"
    set_seed(5)
    #MODE = "ffn"
    dataset = InsiderThreatDataset(
        csv_path="./dataset/r5.2/ExtractedData/dayr5.2.csv",
        days_per_window=5,
        mode=MODE
    )
    # Create global Transformer model
    PERSONALIZED = False
    NUM_CLIENTS = args.num_clients
    num_rounds= args.num_rounds
    epochs= args.epochs
    mu = args.mu
    balanced = (args.balanced == 1)
    base_model = TransformerPaper_days(input_dim=dataset.feature_dim)
    fed_model = FederatedTransformerModelProx(base_model, device=device, personalized=PERSONALIZED)
    
    print("Unique users:", len(set(dataset.users)))
    print("Total samples:", len(dataset.users))
    # Initialize server
    server = Server_fedprox(
        num_client=NUM_CLIENTS,
        num_rounds=num_rounds,
        epochs=epochs,
        model=fed_model,
        balance=balanced,
        mu=mu
    )

    # Split Users
    train_u, val_u, test_u = stratified_user_split(
        dataset.users, 
        np.array([s['y'] for s in dataset.samples]),
        val_ratio=0.1, test_ratio=0.2
    )

    train_u = set(train_u)
    val_u   = set(val_u)
    test_u  = set(test_u)

    val_idx = [i for i, u in enumerate(dataset.users) if u in val_u]
    test_idx = [i for i, u in enumerate(dataset.users) if u in test_u]

    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=16)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=16)

    client_train_loaders = split_transformer_dataset_among_clients_user_level(
        dataset,
        train_u,
        distribution=True,
        ratio_majority=5,   
        ratio_minority=1,  
        num_clients=NUM_CLIENTS,
        batch_size=16
    )
  
    print_client_label_distributions(client_train_loaders)

    
    # Train 
    server.train_server(client_train_loaders, val_loader) 
    path = "./"
    if PERSONALIZED:
        path = "-1" #not implemented yet for personalized
    elif mu > 0:
        path = f"./evaluation/FLProx"
    else:
        path = f"./evaluation/avg"
    
    if balanced:
        path = os.path.join(path,"SMOTE")
    server.plot_training("all_clients", save_path=path)
    server.plot_training("server", save_path=path)
    server.plot_training("client_0", save_path=path)

    # Evaluate
    results = server.test_all_models(test_loader)
    if balanced:
        file_name =f"SMOTE_FDProx_Clients_{NUM_CLIENTS}_Rounds_{num_rounds}_epochs_{epochs}_mu_{mu}_testset.png"
    else:
        file_name =f"NO_SMOTE_FDProx_Clients_{NUM_CLIENTS}_Rounds_{num_rounds}_epochs_{epochs}_mu_{mu}_testset.png"    

    file_name = os.path.join(path, file_name)
    print("Test results:", results)
    plot_server_vs_client_results(results, client_id=0, file_name=file_name)
    print("all done")
    #if balanced:
    #    file_name =f"SMOTE_FDProx_Clients_{NUM_CLIENTS}_Rounds_{num_rounds}_epochs_{epochs}_mu_{mu}.png"
    #else:
    #    file_name =f"NO_SMOTE_FDProx_Clients_{NUM_CLIENTS}_Rounds_{num_rounds}_epochs_{epochs}_mu_{mu}.png"

    #file_name = os.path.join(path, file_name)
    #print(server.history)
    #plot_server_all_metrics(server.history, file_name)
    
