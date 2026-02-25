from ConfigSpace import ConfigurationSpace
from ConfigSpace.hyperparameters import (
    UniformIntegerHyperparameter,
    UniformFloatHyperparameter,
)

from smac import Scenario
from smac import HyperparameterOptimizationFacade

from detection.model import FNN, TransformerCLS, FocalLoss
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from util.explore_extracted_features import compute_metrics, load_dataset, load_dataset_cert, preprocess_and_save, load_dataset_from_processed
import math
device = "cuda" if torch.cuda.is_available() else "cpu"

day_tensor, week_tensor, mask_tensor, label_tensor = preprocess_and_save()
train_loader, val_loader, test_loader, day_dim, week_dim, output_dim, class_weights=load_dataset_from_processed(day_tensor, week_tensor, mask_tensor, label_tensor)
def compute_alpha_from_loader(train_loader, num_classes, device):
    counts = torch.zeros(num_classes)
    for _,_,_, labels in train_loader:
        for c in range(num_classes):
            counts[c] += (labels == c).sum()
    alpha = 1.0 / (counts + 1e-6)
    alpha = alpha / alpha.sum()
    return alpha.to(device)

def train_evaluate(config, seed=5):
    """
    config: dictionary of hyperparameters from SMAC
    Returns: 1 - macro_f1 on validation set
    """
    model_dim = config["model_dim"]
    num_heads = config["num_heads"]
    num_layers = config["num_layers"]
    ffn_hidden = config["ffn_hidden"]
    lr = config["lr"]
    batch_size = config["batch_size"]
    
    # Create model
    model = TransformerCLS(
        day_dim=day_dim,
        week_dim=week_dim,
        model_dim=model_dim,
        num_heads=num_heads,
        num_classes=num_classes,
        max_days=max_days
    ).to(device)
    
    
    
    # Optimizer and criterion
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    alpha = compute_alpha_from_loader(train_loader, num_classes, device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    
    # Small training loop for hyperparameter tuning
    epochs = 3  # keep small to save time
    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    
    # Evaluate macro F1 on validation set
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    macro_f1 = compute_macro_f1(all_labels, all_preds)  # define your function
    return 1 - macro_f1

cs = ConfigurationSpace()

cs.add_hyperparameter(UniformIntegerHyperparameter("model_dim", 128, 512, default_value=256))
cs.add_hyperparameter(UniformIntegerHyperparameter("num_heads", 2, 8, default_value=4))
cs.add_hyperparameter(UniformIntegerHyperparameter("num_layers", 2, 6, default_value=3))
cs.add_hyperparameter(UniformIntegerHyperparameter("ffn_hidden", 128, 512, default_value=256))
cs.add_hyperparameter(UniformFloatHyperparameter("lr", 1e-4, 1e-2, default_value=3e-4))
cs.add_hyperparameter(UniformIntegerHyperparameter("batch_size", 16, 64, default_value=32))

scenario = Scenario({
    "run_obj": "quality",       # Optimize quality metric
    "runcount-limit": 30,       # Max number of evaluations
    "cs": cs,                   # Configuration space
    "deterministic": "true"
})

smac = HyperparameterOptimizationFacade(scenario, train_evaluate)
best_config = smac.optimize()
print("Best configuration found:", best_config)
