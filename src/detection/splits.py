# splits.py
import numpy as np
from sklearn.model_selection import train_test_split

def split_users_by_client(users, num_clients, seed=5):
    # split unique users into num_clients equally --> use for FL later
    rng = np.random.default_rng(seed)
    users = np.unique(users)
    rng.shuffle(users)
    return np.array_split(users, num_clients)


def stratified_user_split(users, labels, val_ratio=0.1, test_ratio=0.2, seed=5):
    # split of unique users into train / val / test sets.

    unique_users = np.unique(users)
    # Assign one label per user 
    unique_users, inverse_idx = np.unique(users, return_inverse=True)
    user_labels = np.zeros(len(unique_users), dtype=labels.dtype)
    for i in range(len(unique_users)):
            user_labels[i] = labels[inverse_idx == i].max()
    train_users, temp_users, train_labels, temp_labels = train_test_split(
        unique_users,
        user_labels,
        test_size=(test_ratio + val_ratio),
        stratify=user_labels,
        random_state=seed
    )

    val_users, test_users, _, _ = train_test_split(
        temp_users,
        temp_labels,
        test_size=test_ratio / (test_ratio + val_ratio), 
        stratify=temp_labels,
        random_state=seed
    )

    return train_users, val_users, test_users


def apply_train_ratio(users, labels, ratio, seed=5):
    #Downsample the normal users to balance with insider users.
    
    rng = np.random.default_rng(seed)

    normal = users[labels == 0]
    insider = users[labels == 1]

    target_normals = min(len(normal), int(ratio * len(insider)))
    selected_normals = rng.choice(normal, size=target_normals, replace=False)

    return np.concatenate([selected_normals, insider])
