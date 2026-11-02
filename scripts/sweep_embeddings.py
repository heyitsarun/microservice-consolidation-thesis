"""
EMB-07: Hyperparameter sweep for GraphSAGE and GAT — random search, 9
configs per model, same GAE edge-reconstruction framework as EMB-03/04.
node2vec (EMB-05) is NOT swept — kept at its fixed defaults as an
ablation baseline, not the thesis's primary method.

Search space (num_layers fixed at 2 — already justified in EMB-03 as
reasonable for this sparse ~30K-node graph, not reopened here):
    hidden_dim in {32, 64, 128}
    out_dim    in {16, 32, 64}
    lr         in {0.001, 0.005, 0.01, 0.05}

Each config trains with EARLY STOPPING on val_auc (patience=30 epochs,
cap 600) rather than a fixed epoch count — EMB-03/04 showed GraphSAGE and
GAT converge at very different speeds (~200 vs ~400 epochs), so a single
fixed budget for the sweep would unfairly favor whichever architecture
happens to converge faster within it.

Saves:
    logs/emb07_sweep_results.csv                  (one row per config)
    models/graphsage_tuned_best.pt / gat_tuned_best.pt
    data/processed/graphsage_embeddings_tuned.pt / gat_embeddings_tuned.pt

Usage (WSL terminal, not the Jupyter kernel):
    python3 scripts/sweep_embeddings.py
"""
import os
import csv
import time
import random
import itertools
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, GAE
from torch_geometric.transforms import RandomLinkSplit

DATA_PATH = "/home/arun_balachandran/microservice-thesis/notebooks/data/processed/graph_data.pt"
MODEL_DIR = "models"
LOG_DIR = "logs"
RESULTS_CSV = os.path.join(LOG_DIR, "emb07_sweep_results.csv")

HIDDEN_DIMS = [32, 64, 128]
OUT_DIMS = [16, 32, 64]
LRS = [0.001, 0.005, 0.01, 0.05]
N_CONFIGS_PER_MODEL = 9
MAX_EPOCHS = 600
PATIENCE = 30
VAL_RATIO = 0.05
TEST_RATIO = 0.10
SWEEP_SEED = 42


class SAGEEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)
        return x


class GATEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads, concat=True)
        self.conv2 = GATConv(hidden_channels, out_channels, heads=1, concat=False)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x


def sample_configs(n, seed):
    rng = random.Random(seed)
    all_combos = list(itertools.product(HIDDEN_DIMS, OUT_DIMS, LRS))
    return rng.sample(all_combos, k=min(n, len(all_combos)))


def train_one(encoder_cls, config, train_data, val_data, device, tag):
    hidden_dim, out_dim, lr = config
    torch.manual_seed(SWEEP_SEED)

    in_channels = train_data.x.shape[1]
    encoder = encoder_cls(in_channels, hidden_dim, out_dim)
    model = GAE(encoder).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_auc, best_val_ap = 0.0, 0.0
    best_state = {k: v.clone() for k, v in encoder.state_dict().items()}
    epochs_since_improve = 0
    start = time.time()
    epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        z = model.encode(train_data.x, train_data.edge_index)
        pos_train_edges = train_data.edge_label_index[:, train_data.edge_label == 1]
        loss = model.recon_loss(z, pos_train_edges)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            z = model.encode(train_data.x, train_data.edge_index)
            pos_edge = val_data.edge_label_index[:, val_data.edge_label == 1]
            neg_edge = val_data.edge_label_index[:, val_data.edge_label == 0]
            val_auc, val_ap = model.test(z, pos_edge, neg_edge)

        if val_auc > best_val_auc:
            best_val_auc, best_val_ap = val_auc, val_ap
            best_state = {k: v.clone() for k, v in encoder.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        if epochs_since_improve >= PATIENCE:
            break

    wall_time = time.time() - start
    print(f"  [{tag}] hidden={hidden_dim} out={out_dim} lr={lr} -> "
          f"best_val_auc={best_val_auc:.4f} best_val_ap={best_val_ap:.4f} "
          f"(stopped epoch {epoch}, {wall_time:.1f}s)")

    return {
        "model": tag, "hidden_dim": hidden_dim, "out_dim": out_dim, "lr": lr,
        "best_val_auc": best_val_auc, "best_val_ap": best_val_ap,
        "epochs_run": epoch, "wall_time_sec": round(wall_time, 1),
    }, best_state


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data = torch.load(DATA_PATH, weights_only=False)
    print(data)

    transform = RandomLinkSplit(
        num_val=VAL_RATIO, num_test=TEST_RATIO,
        is_undirected=False,
        add_negative_train_samples=False, neg_sampling_ratio=1.0,
    )
    train_data, val_data, test_data = transform(data)
    train_data, val_data = train_data.to(device), val_data.to(device)

    sage_configs = sample_configs(N_CONFIGS_PER_MODEL, seed=SWEEP_SEED)
    gat_configs = sample_configs(N_CONFIGS_PER_MODEL, seed=SWEEP_SEED + 1)

    results = []
    best_sage = (0.0, None, None)
    best_gat = (0.0, None, None)

    print(f"\n=== Sweeping GraphSAGE ({len(sage_configs)} configs) ===")
    for cfg in sage_configs:
        row, state = train_one(SAGEEncoder, cfg, train_data, val_data, device, "graphsage")
        results.append(row)
        if row["best_val_auc"] > best_sage[0]:
            best_sage = (row["best_val_auc"], state, cfg)

    print(f"\n=== Sweeping GAT ({len(gat_configs)} configs) ===")
    for cfg in gat_configs:
        row, state = train_one(GATEncoder, cfg, train_data, val_data, device, "gat")
        results.append(row)
        if row["best_val_auc"] > best_gat[0]:
            best_gat = (row["best_val_auc"], state, cfg)

    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved all {len(results)} sweep results -> {RESULTS_CSV}")

    for tag, (val_auc, state, cfg), encoder_cls, embed_path, model_path in [
        ("graphsage", best_sage, SAGEEncoder, "/home/arun_balachandran/microservice-thesis/notebooks/data/processed/graphsage_embeddings_tuned.pt", "models/graphsage_tuned_best.pt"),
        ("gat", best_gat, GATEncoder, "/home/arun_balachandran/microservice-thesis/notebooks/data/processed/gat_embeddings_tuned.pt", "models/gat_tuned_best.pt"),
    ]:
        hidden_dim, out_dim, lr = cfg
        encoder = encoder_cls(data.num_node_features, hidden_dim, out_dim)
        encoder.load_state_dict(state)
        encoder.eval().to(device)
        torch.save(encoder.state_dict(), model_path)

        with torch.no_grad():
            full_data = data.to(device)
            final_z = encoder(full_data.x, full_data.edge_index).cpu()
        torch.save(final_z, embed_path)

        print(f"\nBest {tag}: hidden={hidden_dim} out={out_dim} lr={lr} "
              f"val_auc={val_auc:.4f} -> {embed_path} {tuple(final_z.shape)}")


if __name__ == "__main__":
    main()