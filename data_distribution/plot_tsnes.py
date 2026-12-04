import os
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "24"
os.environ["OPENBLAS_NUM_THREADS"] = "24"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

folder = Path(__file__).resolve().parent

train = pd.read_csv(
    folder / "D:\selfstudy3\HGNNBan\HGNNBAN-main\data_distribution\inductive_train_8_features.csv", dtype=np.float32
).drop(columns="Y")
test = pd.read_csv(
    folder / "D:\selfstudy3\HGNNBan\HGNNBAN-main\data_distribution\inductive_target_test_8_features.csv", dtype=np.float32
).drop(columns="Y")


features = pd.concat([train, test], ignore_index=True).to_numpy()
coords = TSNE(n_components=2, init="random", random_state=42).fit_transform(features)

n_train = len(train)
train_coords = coords[:n_train]
test_coords = coords[n_train:]

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(
    train_coords[:, 0], train_coords[:, 1],
    color="red", marker="o", alpha=0.5, s=10, label="Source train",
)
ax.scatter(
    test_coords[:, 0], test_coords[:, 1],
    color="orange", marker="^", alpha=0.5, s=10, label="Target test",
)
ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
ax.legend()

fig.savefig(
    folder / "bindingDB_inductive_st_tsne_domains.png",
    bbox_inches="tight",
    dpi=600,
)
plt.show()
