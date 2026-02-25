import pandas as pd
from torch.utils.data import DataLoader, Subset, TensorDataset
from sklearn.model_selection import train_test_split
import numpy as np
import torch
from tqdm import tqdm
from sklearn.utils.class_weight import compute_class_weight
import os
def load_data(file_path):
    df = pd.read_csv(file_path)
    # print(df.head())
    # print(df.info())
    # print(df.keys().to_list())
    return df

def compute_metrics(y_true, y_pred, multiple_classes=False):
    from sklearn.metrics import recall_score, f1_score, confusion_matrix, roc_auc_score
    if multiple_classes:
        roc_auc = roc_auc_score(y_true, y_pred, multi_class='ovr')
    else:
        roc_auc = roc_auc_score(y_true, y_pred)
    
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    cm = confusion_matrix(y_true, y_pred)
    FPR = cm[0][1] / (cm[0][1] + cm[0][0])

    return {
        "roc_auc": roc_auc,
        "macro_recall": recall,
        "macro_f1_score": f1,
        "confusion_matrix": cm,
        "FPR": FPR
    }

def build_sequences(df, seq_len, feature_cols):
    sequences = []
    labels = []

    for _, user_df in df.groupby("user"):
        user_df = user_df.sort_values("starttime")

        X = user_df[feature_cols].to_numpy()
        y = user_df["insider"].iloc[0]

        # sliding windows
        for i in range(0, len(X) - seq_len + 1):
            sequences.append(X[i:i+seq_len])
            labels.append(1 if y > 0 else 0)

    return np.array(sequences), np.array(labels)

def pad_days(days_array, max_days, day_dim):
    """
    days_array: (num_days, day_dim)
    returns:
        padded_days: (max_days, day_dim)
        day_mask: (max_days,) True for real day, False for pad
    """
    num_days = days_array.shape[0]
    padded = np.zeros((max_days, day_dim), dtype=np.float32)
    padded[:num_days] = days_array
    mask = np.zeros(max_days, dtype=bool)
    mask[:num_days] = True
    return padded, mask


def load_dataset_cert(batch_size=32, all_classes=False):
    # --- Load CSVs ---
    file_path = "./dataset/r5.2/ExtractedData/dayr5.2.csv"
    days_df = pd.read_csv(file_path)

    file_path = "./dataset/r5.2/ExtractedData/weekr5.2.csv"
    week_df = pd.read_csv(file_path)

    # Optional: filter classes
    if all_classes:
        allowed_classes = [0,1,2,3,4]
    else:
        allowed_classes = [0,4]

    week_df = week_df.loc[week_df["insider"].isin(allowed_classes)]
    days_df = days_df.loc[days_df["insider"].isin(allowed_classes)]
   # removed_cols = ["user", "week", "starttime", "endtime", "insider"]
    #X_features = dataset.drop(columns=removed_cols).to_numpy()
    # Features
    week_features_cols = [c for c in week_df.columns if c not in ["user","week", "starttime", "endtime","insider"]]
    day_features_cols  = [c for c in days_df.columns if c not in ["user","week", "starttime", "endtime","day"]]

    sequences = []
    week_feats_list = []
    attention_masks = []
    labels = []

    # --- Build sequences ---
    for (user, week), week_row in week_df.groupby(["user","week"]):
        # weekly features
        week_feats = week_row[week_features_cols].to_numpy().astype(np.float32)

        # daily features for this user-week
        day_rows = days_df[(days_df["user"]==user) & (days_df["week"]==week)]
        day_rows = day_rows.sort_values("day")
        if day_rows.empty:
            continue  # skip weeks with no days

        day_feats = day_rows[day_features_cols].to_numpy().astype(np.float32)
        padded_days, day_mask = pad_days(day_feats, 7, day_feats.shape[1])

        # build full attention mask
        # special tokens: CLS, WEEK_TOKEN, WEEK_FEATS, SEP = 4
        full_mask = np.concatenate([np.ones(4,dtype=bool), day_mask])

        sequences.append(padded_days)
        week_feats_list.append(week_feats)
        attention_masks.append(full_mask)
        labels.append(1 if week_row["insider"].values[0] > 0 else 0)

    # Convert to tensors
    day_tensor = torch.tensor(np.stack(sequences), dtype=torch.float32)
    week_tensor = torch.tensor(np.stack(week_feats_list), dtype=torch.float32)
    mask_tensor = torch.tensor(np.stack(attention_masks), dtype=torch.bool)
    label_tensor = torch.tensor(labels, dtype=torch.long)

    # Train/val/test split
    indices = np.arange(len(labels))
    train_idx, temp_idx = train_test_split(indices, test_size=0.3, stratify=label_tensor.numpy(), random_state=5)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.66, stratify=label_tensor[temp_idx].numpy(), random_state=5)

    # Create TensorDataset with day features, week features, mask, labels
    dataset = TensorDataset(day_tensor, week_tensor, mask_tensor, label_tensor)

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(Subset(dataset, test_idx), batch_size=batch_size, shuffle=False)

    day_dim = day_tensor.shape[2]
    week_dim = week_tensor.shape[1]
    output_dim = len(np.unique(labels))

    return train_loader, val_loader, test_loader, day_dim, week_dim, output_dim


def load_dataset(data_type, all_classes = False,archictecture="transformer", ):
    if data_type == "days":
        file_path = "./dataset/r5.2/ExtractedData/dayr5.2.csv"
    elif data_type == "weeks":
        file_path = "./dataset/r5.2/ExtractedData/weekr5.2.csv"
    
    dataset = load_data(file_path)
    if all_classes:
        allowed_classes = [0,1,2,3,4]
    else:
       allowed_classes = [0,4]

    dataset = dataset.loc[dataset["insider"].isin(allowed_classes)]
    Y_labels = dataset["insider"].to_numpy()
    Y_labels = np.array([1 if y > 0 else 0 for y in Y_labels])
    
    removed_cols = ["user", "week", "starttime", "endtime", "insider"]
    X_features = dataset.drop(columns=removed_cols).to_numpy()
    train_idx, temp_idx = train_test_split(range(len(Y_labels)), test_size=0.3, random_state=5, stratify=Y_labels)
    temp_labels = Y_labels[temp_idx]

    val_idx, test_idx = train_test_split(temp_idx, test_size=0.66, random_state=5, stratify=temp_labels)

    dataset = TensorDataset(
        torch.tensor(X_features, dtype=torch.float32),
        torch.tensor(Y_labels, dtype=torch.long),
    )
    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    test_set = Subset(dataset, test_idx)
    
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=32, shuffle=False)
    test_loader  = DataLoader(test_set,  batch_size=32, shuffle=False)
    feature_dim = X_features.shape[1]
    output_dim = len(set(Y_labels))
    return train_loader, val_loader, test_loader, feature_dim, output_dim



def preprocess_and_save(all_classes=False, max_days=7, save_path="./processed_dataset.pt"):
    if os.path.exists(save_path):
        print("Loading processed dataset from disk...")
        return torch.load(save_path)

    print("Processing dataset from CSVs...")
    file_path = "./dataset/r5.2/ExtractedData/dayr5.2.csv"
    days_df = pd.read_csv(file_path)

    file_path = "./dataset/r5.2/ExtractedData/weekr5.2.csv"
    week_df = pd.read_csv(file_path)

    # Filter allowed classes
    if all_classes:
        allowed_classes = [0,1,2,3,4]
    else:
        allowed_classes = [0,4]
    week_df = week_df.loc[week_df["insider"].isin(allowed_classes)]

    week_features_cols = [c for c in week_df.columns if c not in ["user","week","insider"]]
    day_features_cols = [c for c in days_df.columns if c not in ["user","week","day"]]

    # Map each (user, week) to an index
    grouped_week = week_df.set_index(["user", "week"]).sort_index()
    grouped_days = days_df.set_index(["user", "week"]).sort_index()

    print(grouped_days.head())
    print(grouped_week.head())
    #return
    sequences = []
    week_feats_list = []
    attention_masks = []
    labels = []
    number_skipped = 0
    # Use vectorized iteration via index
    all_week_keys = week_df.set_index(["user","week"]).index.unique()
    for key in tqdm(all_week_keys, desc="Processing user-weeks"):
        week_row = grouped_week.loc[key]
        week_feats = week_row[week_features_cols].to_numpy(dtype=np.float32)
        # Handle single row vs multiple row selection
        if week_feats.ndim == 1:
            week_feats = week_feats.reshape(1,-1)
        week_feats = week_feats[0]

        # Days
        try:
            day_rows = grouped_days.loc[key]
            if isinstance(day_rows, pd.Series):
                day_feats = day_rows[day_features_cols].to_numpy().reshape(1,-1)
            else:
                day_feats = day_rows[day_features_cols].to_numpy()
        except KeyError:
            print(key)

            number_skipped += 1
            continue  # skip if no days

        # Pad days

        num_days = min(day_feats.shape[0], max_days)
        padded_days = np.zeros((max_days, day_feats.shape[1]), dtype=np.float32)
        padded_days[:num_days] = day_feats[:num_days]

        # Attention mask (4 special tokens + real days)
        mask = np.zeros(max_days+4, dtype=bool)
        mask[:4] = True
        mask[4:4+num_days] = True

        sequences.append(padded_days)
        week_feats_list.append(week_feats)
        attention_masks.append(mask)
        labels.append(1 if week_row["insider"] > 0 else 0)
    print(f"Number of user-weeks skipped due to missing days: {number_skipped}")
    # Convert to tensors
    day_tensor = torch.tensor(np.stack(sequences), dtype=torch.float32)
    week_tensor = torch.tensor(np.stack(week_feats_list), dtype=torch.float32)
    mask_tensor = torch.tensor(np.stack(attention_masks), dtype=torch.bool)
    label_tensor = torch.tensor(labels, dtype=torch.long)

    # Save processed dataset
    torch.save((day_tensor, week_tensor, mask_tensor, label_tensor), save_path)
    print(f"Processed dataset saved to {save_path}")

    return day_tensor, week_tensor, mask_tensor, label_tensor

def load_dataset_from_processed(day_tensor, week_tensor, mask_tensor, label_tensor, batch_size=32, test_size=0.3, val_size=0.66):

    # Train / val / test split
    indices = np.arange(len(label_tensor))
    train_idx, temp_idx = train_test_split(indices, test_size=test_size, stratify=label_tensor.numpy(), random_state=5)
    temp_labels = label_tensor[temp_idx]

    val_idx, test_idx = train_test_split(temp_idx, test_size=val_size, stratify=temp_labels, random_state=5)
    train_labels = label_tensor[train_idx].numpy()

    # Separate classes
    minority_idx = train_idx[train_labels == 1]
    majority_idx = train_idx[train_labels == 0]

    # Desired ratio: 1 minority : 6 majority
    max_majority = min(len(majority_idx), 6 * len(minority_idx))

    # Randomly sample majority class
    rng = np.random.default_rng(seed=5)
    majority_idx_sampled = rng.choice(
        majority_idx,
        size=max_majority,
        replace=False
    )

    # Final balanced training indices
    train_idx_balanced = np.concatenate([minority_idx, majority_idx_sampled])
    rng.shuffle(train_idx_balanced)

    # ✅ Use this for training
    train_idx = train_idx_balanced
    dataset = TensorDataset(day_tensor, week_tensor, mask_tensor, label_tensor)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(Subset(dataset, test_idx), batch_size=batch_size, shuffle=False)
    
    day_dim = day_tensor.shape[2]
    week_dim = week_tensor.shape[1]
    output_dim = len(label_tensor.unique())
    train_labels_balanced = label_tensor[train_idx].numpy()

    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(train_labels_balanced), y=train_labels_balanced
    )

    return train_loader, val_loader, test_loader, day_dim, week_dim, output_dim, class_weights

def preprocess_and_save_day_only(
    all_classes=False,
    max_days=7,
    save_path="./processed_dataset_day_only.pt"
):
    if os.path.exists(save_path):
        print("Loading processed dataset from disk...")
        return torch.load(save_path)

    print("Processing dataset from CSVs (DAY ONLY)...")

    days_df = pd.read_csv("./dataset/r5.2/ExtractedData/dayr5.2.csv")
    week_df = pd.read_csv("./dataset/r5.2/ExtractedData/weekr5.2.csv")

    # Filter allowed classes
    if all_classes:
        allowed_classes = [0, 1, 2, 3, 4]
    else:
        allowed_classes = [0, 4]

    week_df = week_df.loc[week_df["insider"].isin(allowed_classes)]

    # Feature columns
    day_features_cols = [c for c in days_df.columns if c not in ["user", "week", "day"]]

    # Index by (user, week)
    grouped_days = days_df.set_index(["user", "week"]).sort_index()
    grouped_week = week_df.set_index(["user", "week"]).sort_index()

    sequences = []
    attention_masks = []
    labels = []

    skipped = 0
    all_keys = grouped_week.index.unique()

    for key in tqdm(all_keys, desc="Processing user-weeks"):
        try:
            day_rows = grouped_days.loc[key]
        except KeyError:
            skipped += 1
            continue

        if isinstance(day_rows, pd.Series):
            day_feats = day_rows[day_features_cols].to_numpy().reshape(1, -1)
        else:
            day_feats = day_rows[day_features_cols].to_numpy()

        # Pad / truncate days
        num_days = min(len(day_feats), max_days)
        padded_days = np.zeros((max_days, day_feats.shape[1]), dtype=np.float32)
        padded_days[:num_days] = day_feats[:num_days]

        # Attention mask: CLS + days + SEP
        mask = np.zeros(2 + max_days, dtype=bool)
        mask[0] = True                  # CLS
        mask[1:1 + num_days] = True     # real days
        mask[-1] = True                 # SEP

        label = 1 if grouped_week.loc[key]["insider"] > 0 else 0

        sequences.append(padded_days)
        attention_masks.append(mask)
        labels.append(label)

    print(f"Skipped {skipped} user-weeks without day data")

    day_tensor = torch.tensor(np.stack(sequences), dtype=torch.float32)
    mask_tensor = torch.tensor(np.stack(attention_masks), dtype=torch.bool)
    label_tensor = torch.tensor(labels, dtype=torch.long)

    torch.save((day_tensor, mask_tensor, label_tensor), save_path)
    print(f"Saved processed dataset to {save_path}")

    return day_tensor, mask_tensor, label_tensor
def load_dataset_from_processed_day_only(
    day_tensor,
    mask_tensor,
    label_tensor,
    batch_size=32,
    test_size=0.3,
    val_size=0.66,
):
    indices = np.arange(len(label_tensor))

    # Initial stratified split
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=label_tensor.numpy(),
        random_state=5
    )

    temp_labels = label_tensor[temp_idx].numpy()
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=val_size,
        stratify=temp_labels,
        random_state=5
    )

    # ===============================
    # 🔥 REBALANCE TRAIN SET (1:6)
    # ===============================
    train_labels = label_tensor[train_idx].numpy()

    minority_idx = train_idx[train_labels == 1]
    majority_idx = train_idx[train_labels == 0]

    max_majority = min(len(majority_idx), 6 * len(minority_idx))
    rng = np.random.default_rng(seed=5)

    majority_idx_sampled = rng.choice(
        majority_idx,
        size=max_majority,
        replace=False
    )

    train_idx_balanced = np.concatenate([minority_idx, majority_idx_sampled])
    rng.shuffle(train_idx_balanced)
    train_idx = train_idx_balanced

    # Dataset & loaders
    dataset = TensorDataset(day_tensor, mask_tensor, label_tensor)

    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=batch_size,
        shuffle=False
    )
    test_loader = DataLoader(
        Subset(dataset, test_idx),
        batch_size=batch_size,
        shuffle=False
    )

    # Dimensions
    day_dim = day_tensor.shape[2]
    output_dim = len(label_tensor.unique())

    # ===============================
    # ✅ Correct class weights
    # ===============================
    train_labels_balanced = label_tensor[train_idx].numpy()
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_labels_balanced),
        y=train_labels_balanced
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    return train_loader, val_loader, test_loader, day_dim, output_dim, class_weights


if __name__ == "__main__":
    file_path = "../dataset/r5.2/ExtractedData/weekr5.2.csv"
    data = load_data(file_path)
    print(data.head())
    print(data["week"].unique())
    print(data["starttime"].unique())
    feature_cols = data.columns.difference(["user", "week", "starttime", "endtime", "insider"])


    sequences, labels = build_sequences(data, seq_len=4, feature_cols=feature_cols)
    print("Sequences shape:", sequences.shape)
    print("Labels shape:", labels.shape)

    file_path = "../dataset/r5.2/ExtractedData/dayr5.2.csv"
    data = load_data(file_path)
    print(data.head())
    #print(data.info())
    print(data["day"].unique())
    print(data["week"].unique())