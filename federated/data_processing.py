from typing import Dict, List

import numpy as np
from sklearn.model_selection import train_test_split


def prepare_client_splits(
    client_data: List[Dict],
    min_samples: int = 6,
    test_size: float = 0.25,
    random_state: int = 42,
) -> List[Dict]:
    """Split each client into train/test for federated rounds."""
    split_clients: List[Dict] = []
    for client in client_data:
        Xc = np.asarray(client["X"], dtype=float)
        yc = np.asarray(client["y"], dtype=float).reshape(-1)
        if len(yc) < min_samples:
            continue
        X_train, X_test, y_train, y_test = train_test_split(
            Xc,
            yc,
            test_size=test_size,
            random_state=random_state,
        )
        split_clients.append(
            {
                "client_id": client["client_id"],
                "X_train": X_train,
                "y_train": y_train,
                "X_test": X_test,
                "y_test": y_test,
            }
        )
    return split_clients
