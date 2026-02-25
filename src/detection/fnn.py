import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from detection.fnn_model import FederatedFNNModel, FederatedFNNModelProx, TransformerPaper_days, FNN, FocalLoss, FederatedTransformerModel, FederatedTransformerModelProx
from detection.insider_threat_dataset import InsiderThreatDataset, split_dataset_among_clients, split_fnn_dataset_among_clients_user_level
from detection.splits import stratified_user_split
from util.explore_extracted_features import compute_metrics
from util.FL_setting import Server_fedprox
device = "cuda" if torch.cuda.is_available() else "cpu"
import random
from sklearn.metrics import confusion_matrix, f1_score, recall_score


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

# def evaluate_and_save(model, loader, output_dir, mode_name="unknown", is_transformer=True):
#     os.makedirs(output_dir, exist_ok=True)
#     model.eval()
#     preds, targets = [], []
    
#     with torch.no_grad():
#         for batch in loader:
#             x, y = batch['x'].to(device), batch['y'].to(device)
#             if is_transformer:
#                 mask = batch['padding_mask'].to(device)
#                 out = model(x, padding_mask=mask)
#             else:
#                 out = model(x)
#             preds.extend(torch.argmax(out, dim=1).cpu().numpy())
#             targets.extend(y.cpu().numpy())
    
#     metrics = compute_metrics(np.array(targets), np.array(preds))
    
#     # save results with mode name 
#     results_file = os.path.join(output_dir, f"results_{mode_name}.txt")
#     with open(results_file, "w") as f:
#         f.write(f"--- Performance Report for Mode: {mode_name.upper()} ---\n\n")
#         for k, v in metrics.items():
#             if k != 'confusion_matrix': 
#                 f.write(f"{k}: {v}\n")
    
#     # save confusion Matrix with mode and title 
#     plt.figure(figsize=(8, 6))
#     sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues')
#     plt.title(f"Confusion Matrix - {mode_name.upper()}")
#     plt.ylabel('Actual Label')
#     plt.xlabel('Predicted Label')
    
#     cm_file = os.path.join(output_dir, f"confusion_matrix_{mode_name}.png")
#     plt.savefig(cm_file)
#     plt.close()
    
#     print(f"Saved evaluation results to {results_file}")

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)

def plot_client_all_metrics(history, client_id, file_name_prefix):
    """
    Plots scalar metrics + loss per epoch for first and last round.
    """
    client_history = history["clients"][client_id]

    for round_name in ["first_round", "last_round"]:
        epoch_logs = client_history.get(round_name, [])
        if not epoch_logs:
            continue

        epochs = [e["epoch"] for e in epoch_logs]

        first_metrics = epoch_logs[0]["metrics"]
        scalar_metrics = [
            k for k, v in first_metrics.items() if np.isscalar(v)
        ]

        plt.figure(figsize=(10, 6))

        for metric_name in scalar_metrics:
            values = [e["metrics"][metric_name] for e in epoch_logs]
            plt.plot(epochs, values, marker='o', label=metric_name)

        losses = [e["loss"] for e in epoch_logs]
        plt.plot(epochs, losses, marker='x', linestyle='--', label='loss')

        plt.xlabel("Local Epoch")
        plt.ylabel("Value")
        plt.title(f"Client {client_id} – {round_name}")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        fname = f"{file_name_prefix}_client{client_id}_{round_name}.png"
        plt.savefig(fname)
        plt.close()
def plot_all_clients(history, name_prefix):
    """
    Plots all clients' first and last round metrics in one figure for comparison.
    """
    num_clients = len(history["clients"])
    for client_id in range(num_clients):
        plot_client_all_metrics(history, client_id, name_prefix)

def plot_server_all_metrics(history, name_file):
    """
    Plots all scalar metrics + loss for the server across all rounds,
    using all available information (not just the first round).
    """
    print("Plotting the results from the server")
    rounds = [r["round"] for r in history["server"]["rounds"]]

    # Gather all scalar metric names across all rounds
    scalar_metrics_set = set()
    for r in history["server"]["rounds"]:
        for k, v in r["metrics"].items():
            if is_scalar(v):
                scalar_metrics_set.add(k)
    scalar_metrics = sorted(list(scalar_metrics_set))  # sort for consistent order

    plt.figure(figsize=(10, 6))

    # Plot each scalar metric across rounds
    for metric_name in scalar_metrics:
        values = [
            r["metrics"].get(metric_name, np.nan)  # use NaN if missing in a round
            for r in history["server"]["rounds"]
        ]
        plt.plot(rounds, values, marker='o', label=metric_name)

    # Plot loss separately (always scalar)
    losses = [r.get("loss", np.nan) for r in history["server"]["rounds"]]
    plt.plot(rounds, losses, marker='x', linestyle='--', label='loss')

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

def get_table_metrics(y_true, y_probs, threshold=0.5):
    """
    Berechnet binäre Metriken (für Klasse 1) UND Macro-Metriken.
    """
    y_pred = (y_probs >= threshold).astype(int)
    
    # Konfusionsmatrix für FPR
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    # Binäre Metriken (Klasse 1 - für deine Tabelle)
    recall_bin = recall_score(y_true, y_pred, average='binary')
    f1_bin = f1_score(y_true, y_pred, average='binary')
    
    # Macro Metriken (Durchschnitt über beide Klassen)
    recall_macro = recall_score(y_true, y_pred, average='macro')
    f1_macro = f1_score(y_true, y_pred, average='macro')
    
    return {
        "f1_score": f1_bin,
        "recall": recall_bin,
        "fpr": fpr,
        "f1_macro": f1_macro,
        "recall_macro": recall_macro,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn
    }

if __name__ == "__main__":
    # config 
    #MODE = "transformer"
    MODE = "ffn"
    set_seed(5)
    mu = 0.001 # for FedProx,
    #mu = 0 # for FedAvg
    NUM_CLIENTS = 5
    num_rounds=15
    epochs=3
    balance_flag = False # true = with SMOTE, false = no SMOTE

    # load dataset 
    dataset = InsiderThreatDataset(
        csv_path="./dataset/r5.2/ExtractedData/dayr5.2.csv",
        days_per_window=5,
        mode=MODE
    )
    # initialize model based on mode
    if MODE == "transformer":  
        base_model = TransformerPaper_days(input_dim=dataset.feature_dim)
        fed_model = FederatedTransformerModelProx(base_model, device=device)
    else:  # MODE == "ffn": 
        input_dim = dataset.feature_dim * 5  # since we are flattening 5 days of features
        base_model = FNN(input_dim=input_dim, hidden_dim=64, output_dim=2)
        fed_model = FederatedFNNModelProx(base_model, device=device)

    
    print("Unique users:", len(set(dataset.users)))
    print("Total samples:", len(dataset.users))
    # Initialize server
    server = Server_fedprox(
        num_client=NUM_CLIENTS,
        num_rounds=num_rounds,
        epochs=epochs,
        model=fed_model,
        balance=balance_flag,
        mu=mu
    )

    # Split Users
    if MODE == "transformer":
        y_labels = np.array([s['y'] for s in dataset.samples])
    else:  # MODE == "ffn"
        y_labels = dataset.labels 

    train_u, val_u, test_u = stratified_user_split(
        dataset.users, 
        #np.array([s['y'] for s in dataset.samples]),
        y_labels,
        val_ratio=0.1, test_ratio=0.2
    )

    train_u = set(train_u)
    val_u   = set(val_u)
    test_u  = set(test_u)

    val_idx = [i for i, u in enumerate(dataset.users) if u in val_u]
    test_idx = [i for i, u in enumerate(dataset.users) if u in test_u]

    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=16)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=16)

    """  ALT
    client_train_loaders = split_dataset_among_clients(
        dataset,
        train_u,
        num_clients=NUM_CLIENTS,
        batch_size=16
    ) 
    """

    # NEU: Nutzung der FNN-spezifischen User-Level Ratio
    client_train_loaders = split_fnn_dataset_among_clients_user_level(
        dataset=dataset,
        allowed_users=train_u,
        distribution=True,     # Aktiviert das gewünschte Ratio
        ratio_majority=5,      # 5 normale User...
        ratio_minority=1,      # ...auf 1 Insider-User
        num_clients=NUM_CLIENTS,
        batch_size=16,
        seed=5
    )
    print_client_label_distributions(client_train_loaders)
    #print_client_label_distributions(test_loader)

    # Train
    server.train_server(client_train_loaders, val_loader) 
    # server_avg.train_server(client_train_loaders, val_loader)

    # --- EVALUATION ---
    print("\nBerechne Metriken für die Tabelle...")
    # 1. Wahrscheinlichkeiten vom Test-Set holen
    y_true, y_probs = server.model.get_all_probs(test_loader)
    
    # 2. Metriken berechnen (Standard 0.5 für die Tabelle)
    table_stats = get_table_metrics(y_true, y_probs, threshold=0.5)
    
    # --- DYNAMISCHE SPEICHERLOGIK ---
    algo_label = "FedProx" if mu > 0 else "FedAvg"
    smote_label = "WithSMOTE" if balance_flag else "NoSMOTE"
    config_str = f"{MODE}_{algo_label}_{smote_label}_C{NUM_CLIENTS}_mu{mu}"

    # 4. Text-Datei mit allen Werten
    results_file = f"metrics_{config_str}.txt"
    with open(results_file, "w") as f:
        f.write(f"--- ERGEBNISSE FÜR EXPERIMENT: {config_str} ---\n\n")
        
        f.write(f"TABELLEN-WERTE (Klasse 1, Threshold 0.5):\n")
        f.write(f"F1-Score (Binary):   {table_stats['f1_score']:.4f}\n")
        f.write(f"Recall (Binary):     {table_stats['recall']:.4f}\n")
        f.write(f"FPR:                 {table_stats['fpr']:.4f}\n\n")
        
        f.write(f"ZUSÄTZLICHE MACRO-WERTE:\n")
        f.write(f"F1-Score (Macro):    {table_stats['f1_macro']:.4f}\n")
        f.write(f"Recall (Macro):      {table_stats['recall_macro']:.4f}\n")
        
        f.write("-" * 30 + "\n")
        f.write(f"DETAILS: TP={table_stats['tp']}, FP={table_stats['fp']}, "
                f"TN={table_stats['tn']}, FN={table_stats['fn']}\n")

    print(f"\n✅ Tabelle-Metriken in {results_file} gespeichert!")