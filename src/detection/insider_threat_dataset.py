import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset,Subset, DataLoader
from collections import defaultdict


class InsiderThreatDataset(Dataset):
    def __init__(self, csv_path, days_per_window=5, min_windows_per_user=1, mode="transformer", max_windows=15, random_state=42):
        self.mode = mode
        self.max_windows = max_windows
        
        df = pd.read_csv(csv_path).sort_values(["user", "day"])
        # using a window logic to group 5 days into a window
        df["day_idx"] = df.groupby("user").cumcount()
        df["window"] = df["day_idx"] // days_per_window
       # print(df.keys())
         # top 20 Features from Paper
        # TOP_FEATURES = [ # Which paper?
        #     "n_file", "file_n_file_act1", "file_n_to_usb1", "file_n_file_act3",
        #     "file_n_from_usb1", "file_n_docf", "file_docf_n_file_act1", "file_n_pc0",
        #     "file_docf_n_file_act3", "file_docf_n_to_usb1", "file_docf_n_from_usb1",
        #     "file_n_disk1", "file_docf_n_pc0", "file_docf_n_disk1", "n_workhourfile",
        #     "workhourfile_n_file_act1", "workhourfile_n_pc0", "workhourfile_n_to_usb1",
        #     "workhourfile_n_file_act3", "workhourfile_n_from_usb1"
        # ]
        TOP_FEATURES = [
            "n_file", "file_n_file_act1", "file_n_to_usb1", "file_n_file_act3",
            "file_n_from_usb1", "file_n_docf", "file_docf_n_file_act1", "file_n_pc0",
            "file_docf_n_file_act3", "file_docf_n_to_usb1", "file_docf_n_from_usb1",
            "file_n_disk1", "file_docf_n_pc0", "file_docf_n_disk1", "n_workhourfile",
            "workhourfile_n_file_act1", "workhourfile_n_pc0", "workhourfile_n_to_usb1",
            "workhourfile_n_file_act3", "workhourfile_n_from_usb1",
            ### Addtional features
            #  "email_mean_e_att_doc", 
            # #  "file_n-file_act1", "file_n-file_act2", "file_n-file_act3", "file_n-file_act4",
            # #  "email_mean_email_size", "http_mean_url_depth","file_docf_mean_file_depth", "n_usb", "file_mean_file_depth", "file_mean_file_len", "file_mean_file_nwords","file_n_compf","file_docf_mean_file_depth","file_docf_mean_file_len", "file_docf_mean_file_nwords", 
            #  #"email_mean_n_atts", # not sure
            #  "email_mean_e_att_sdoc",
            #  #"file_n-disk0", "file_n-disk1", 
            #  #"http_n-pc0", "http_n-pc1", "http_n-pc2", "http_n-pc3", 
            #  "team", 
            #  "A","E", "N", "O", "C", 
            #  "usb_mean_usb_dur", 
            #  "usb_mean_file_tree_len",
        ]
        
        all_cols = [c for c in df.columns if c not in ["user", "day", "day_idx", "window", "insider", "starttime", "endtime","week"]]
        self.feature_cols = [c for c in all_cols if c in TOP_FEATURES]
        
      #  self.feature_cols = all_cols
        if len(self.feature_cols) == 0:
            self.feature_cols = all_cols

        # 1. Scale data first (Ensures Transformer also gets scaled data)
        self.scaler = StandardScaler()
        df[self.feature_cols] = self.scaler.fit_transform(df[self.feature_cols].astype(np.float32))
        df[self.feature_cols] = df[self.feature_cols].fillna(0) 
        self.feature_dim = len(self.feature_cols)

        # 2. Unified Windowing Logic
        self.samples = []
        for user, user_df in df.groupby("user"):
            user_df = user_df.sort_values("day_idx")
            n_windows = len(user_df) // days_per_window 

            for i in range(n_windows):
                window_df = user_df.iloc[i*days_per_window : (i+1)*days_per_window]
                x = window_df[self.feature_cols].values.astype(np.float32) 
                y = int((window_df["insider"] >= 1).any())
                
                if self.mode != "transformer":
                    x = x.flatten() # 5 days x D features -> 1D vector of (5*D)
                    
                self.samples.append({"user": user, "x": x, "y": y})

        # 3. Create helper arrays for splitting logic
        self.users = np.array([s["user"] for s in self.samples])
        if self.mode != "transformer":
            self.features = np.array([s["x"] for s in self.samples])
            self.labels = np.array([s["y"] for s in self.samples])

    def __len__(self):
        return len(self.samples) if self.mode == "transformer" else len(self.labels)

    def __getitem__(self, idx):
        if self.mode == "transformer":
            # sample = self.samples[idx]
            # x = sample["x"]
            # num_windows = x.shape[0]

            # padded_x = np.zeros((self.max_windows, self.feature_dim), dtype=np.float32)
            # padded_x[:num_windows, :] = x

            # mask = np.zeros((self.max_windows + 1,), dtype=bool)
            # mask[num_windows + 1:] = True

            # return {
            #     "x": torch.tensor(padded_x),
            #     "y": torch.tensor(sample["y"], dtype=torch.long),
            #     "user": sample["user"],
            #     "padding_mask": torch.tensor(mask, dtype=torch.bool)
            # }
            sample = self.samples[idx]
            x = sample["x"]  # shape: [seq_len, feature_dim]
            y = sample["y"]

            # No extra padding needed if all seq_len = days_per_window
            mask = torch.zeros((x.shape[0],), dtype=torch.bool)  # False = not masked

            return {
                "x": torch.tensor(x, dtype=torch.float32),
                "y": torch.tensor(y, dtype=torch.long),
                "user": sample["user"],
                "padding_mask": mask
            }
        else:
            # Simple FNN return
            return {
                "x": torch.tensor(self.features[idx]),
                "y": torch.tensor(self.labels[idx], dtype=torch.long),
                "user": self.users[idx]
            }

def split_dataset_among_clients(
    dataset,
    allowed_users,
    num_clients=3,
    batch_size=16,
    shuffle=True,
    seed=5
):
    rng = np.random.default_rng(seed)

    # Map users to sample indices 
    user_to_indices = defaultdict(list)
    for idx, user in enumerate(dataset.users):
        if user in allowed_users:
            user_to_indices[user].append(idx)

    # Group users by label
    label_to_users = defaultdict(list)
    for user, indices in user_to_indices.items():
        first_idx = indices[0]
        if dataset.mode == "transformer":
            label = dataset.samples[first_idx]["y"]
        else:
            label = dataset.labels[first_idx]
        label_to_users[label].append(user)

    # Shuffle & assign users to clients (Stratified Split)
    for label in label_to_users:
        rng.shuffle(label_to_users[label])

    client_users = {i: [] for i in range(num_clients)}
    for label, users in label_to_users.items():
        splits = np.array_split(users, num_clients)
        for client_id, split in enumerate(splits):
            client_users[client_id].extend(split)

    # Build final indices per client
    client_indices = {i: [] for i in range(num_clients)}
    for client_id, users in client_users.items():
        for u in users:
            client_indices[client_id].extend(user_to_indices[u])

    # Create DataLoaders
    client_loaders = []
    for client_id in range(num_clients):
        subset = Subset(dataset, client_indices[client_id])
        
        g = torch.Generator()
        g.manual_seed(seed + client_id)

        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=g
        )
        client_loaders.append(loader)

    return client_loaders


def split_transformer_dataset_among_clients_user_level(
    dataset,
    allowed_users,
    distribution=False,  # if True → enforce 50:1 ratio
    ratio_majority=5,   # 50
    ratio_minority=1,    # 1
    num_clients=5,
    batch_size=16,
    shuffle=True,
    seed=5,
):

    rng = np.random.default_rng(seed)

    # Filter allowed users
    filtered_samples = [s for s in dataset.samples if s["user"] in allowed_users]

    user_to_indices = {}
    for idx, sample in enumerate(dataset.samples):
        user = sample["user"]
        if user in allowed_users:
            user_to_indices.setdefault(user, []).append(idx)

    # Group users by label
    label_to_users = defaultdict(list)

    for user in user_to_indices:
        user_sample_indices = user_to_indices[user]

        # Get all window labels for this user
        user_labels = [
            dataset.samples[idx]["y"]
            for idx in user_sample_indices
        ]

        # A user is malicious if ANY window is malicious
        user_label = int(any(user_labels))

        label_to_users[user_label].append(user)


    print(label_to_users)

    if distribution:
        if 0 not in label_to_users or 1 not in label_to_users:
            raise ValueError("Dataset must contain both labels 0 and 1")

        majority_users = label_to_users[0]
        minority_users = label_to_users[1]

        rng.shuffle(majority_users)
        rng.shuffle(minority_users)

        # Number of minority users available
        n_minority = len(minority_users)

        # Required majority count for 50:1
        n_majority_required = n_minority * ratio_majority // ratio_minority

        # Limit majority users
        majority_users = majority_users[:n_majority_required]

        print(f"Using {len(majority_users)} majority users and {len(minority_users)} minority users (≈{ratio_majority}:1 ratio)")

        # Rebuild label_to_users with enforced distribution
        label_to_users = {
            0: majority_users,
            1: minority_users
        }

    # 5️huffle users inside each label
    for label in label_to_users:
        rng.shuffle(label_to_users[label])

    # Assign users to clients (balanced per label)
    client_users = {i: [] for i in range(num_clients)}

    for label, users in label_to_users.items():
        splits = np.array_split(users, num_clients)
        for client_id, split in enumerate(splits):
            client_users[client_id].extend(split)

    # Build indices per client
    client_indices = {i: [] for i in range(num_clients)}
    for client_id, users in client_users.items():
        for u in users:
            client_indices[client_id].extend(user_to_indices[u])

    # Create DataLoaders
    client_loaders = []

    for client_id in range(num_clients):
        subset = Subset(dataset, client_indices[client_id])

        g = torch.Generator()
        g.manual_seed(seed + client_id)

        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=g
        )

        client_loaders.append(loader)

    return client_loaders

def split_fnn_dataset_among_clients_user_level(
    dataset,
    allowed_users,
    distribution=True, 
    ratio_majority=5,  # 5 normal user
    ratio_minority=1,  # 1 Insider
    num_clients=5,
    batch_size=16,
    seed=5,
):
    rng = np.random.default_rng(seed)

    # Group users → sample indices
    user_to_indices = {}
    for idx, user in enumerate(dataset.users):
        if user in allowed_users:
            user_to_indices.setdefault(user, []).append(idx)

    # group users by label (0 = normal, 1 = insider)
    label_to_users = {0: [], 1: []}
    for user, indices in user_to_indices.items():
        # a user is an insider if ANY of their samples is labeled as 1
        user_labels = dataset.labels[indices]
        user_label = 1 if np.any(user_labels == 1) else 0
        label_to_users[user_label].append(user)

    # force ratio if desired
    if distribution:
        maj_users = label_to_users[0]
        min_users = label_to_users[1]
        rng.shuffle(maj_users)
        
        n_maj_required = len(min_users) * ratio_majority // ratio_minority
        label_to_users[0] = maj_users[:n_maj_required]
        
        print(f"FNN Split: {len(label_to_users[0])} Normal-User & {len(label_to_users[1])} Insider-User")

    # distribute users to clients 
    client_users = {i: [] for i in range(num_clients)}
    for label in [0, 1]:
        users = label_to_users[label]
        rng.shuffle(users)
        splits = np.array_split(users, num_clients)
        for c_id, split in enumerate(splits):
            client_users[c_id].extend(split)

    # create DataLoaders
    client_loaders = []
    for c_id in range(num_clients):
        indices = []
        for u in client_users[c_id]:
            indices.extend(user_to_indices[u])
        
        subset = Subset(dataset, indices)
        client_loaders.append(DataLoader(subset, batch_size=batch_size, shuffle=True))

    return client_loaders
