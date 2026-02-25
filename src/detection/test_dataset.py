# from detection.insider_threat_dataset import InsiderThreatDataset, split_transformer_dataset_among_clients
# from detection.splits import stratified_user_split

# from torch.utils.data import DataLoader, Subset
# import numpy as np
import pandas as pd

MODE = "transformer"
    #MODE = "ffn"
csv_path="./dataset/r5.2/ExtractedData/dayr5.2.csv"


df = pd.read_csv(csv_path).sort_values(["user", "day"])

list_of_features = [c for c in df.columns if c not in ["user", "day", "day_idx", "window", "insider", "starttime", "endtime","week"]]
text = "All features in the dataset: " + ", ".join(list_of_features)
# save text to file
with open("all_features.txt", "w") as f:
    f.write(text)

# NUM_CLIENTS =2

# print(len(set(dataset.users)))
# print(len(list(dataset.users)))

# # Split Users
# train_u, val_u, test_u = stratified_user_split(
#     dataset.users, 
#     np.array([s['y'] for s in dataset.samples]),
#     val_ratio=0.1, test_ratio=0.2
# )
# print(len(dataset))
# print(len(train_u))
# print(len(val_u))
# print(len(test_u))
# train_u = set(train_u)
# val_u   = set(val_u)
# test_u  = set(test_u)

# train_idx = [i for i, u in enumerate(dataset.users) if u in train_u]
# print(len(train_idx))
# val_idx = [i for i, u in enumerate(dataset.users) if u in val_u]
# test_idx = [i for i, u in enumerate(dataset.users) if u in test_u]

# train_loader = DataLoader(Subset(dataset, train_idx), batch_size=16, shuffle=True)
# print(len(train_loader))
# val_loader = DataLoader(Subset(dataset, val_idx), batch_size=16)
# test_loader = DataLoader(Subset(dataset, test_idx), batch_size=16)
# print(len(test_loader))
# train_dataset = dataset # Adapt dataset to really use of it
# client_train_loaders = split_transformer_dataset_among_clients(
#     train_dataset,
#     num_clients=NUM_CLIENTS,
#     batch_size=16
# )

# all_users = []

# for loader in client_train_loaders:
#     for batch in loader:
#         all_users.extend(batch["user"].tolist())

# print("Total unique users:", len(set(all_users)))
# print("Total samples:", len(all_users))
