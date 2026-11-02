"""
Train an unsupervised GAT encoder (GAE: GATConv encoder + inner-product
decoder, reconstructing edges) on the consolidation-thesis service graph.
Same GAE training framework as scripts/train_graphsage.py (EMB-03) —
only the encoder architecture differs, to isolate that as the comparison
variable between EMB-03 and EMB-04.

Loads data/processed/graph_data.pt (built in 03_GNN_Embeddings.ipynb, EMB-01/02).
Saves:
    models/gat_best.pt                    (encoder state_dict, best val AUC)
    models/gat_final.pt                   (encoder state_dict, final epoch)
    data/processed/gat_embeddings.pt      (final [30639, OUT_DIM] node embeddings)
    logs/gat_training_log.csv             (per-epoch loss/val_auc/val_ap)

Usage (run in a WSL terminal, not the Jupyter kernel):
    python3 scripts/train_gat.py
"""
import os
import csv
import torch
from torch_geometric.nn import GATConv, GAE
from torch_geometric.transforms import RandomLinkSplit
import torch.nn.functional as F

DATA_PATH = "/home/arun_balachandran/microservice-thesis/notebooks/data/processed/graph_data.pt"
MODEL_DIR = "models"
LOG_DIR = "logs"
EMBED_OUT = "/home/arun_balachandran/microservice-thesis/notebooks/data/processed/gat_embeddings.pt"

HIDDEN_DIM = 64      # same as EMB-03, for a fair architecture-only comparison
OUT_DIM = 32          # same as EMB-03
HEADS = 4
LR = 0.01
EPOCHS = 400
CHECKPOINT_EVERY = 20
VAL_RATIO = 0.05
TEST_RATIO = 0.10
SEED = 42


class GATEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4):
        super().__init__()
        # Layer 1: concat heads -> hidden_channels total (hidden/heads per head)
        self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads, concat=True)
        # Layer 2: single head, no concat -> exactly out_channels
        self.conv2 = GATConv(hidden_channels, out_channels, heads=1, concat=False)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x


def main():
    torch.manual_seed(SEED)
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

    encoder = GATEncoder(data.num_node_features, HIDDEN_DIM, OUT_DIM, heads=HEADS)
    model = GAE(encoder).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    log_path = os.path.join(LOG_DIR, "gat_training_log.csv")
    best_val_auc = 0.0

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "val_auc", "val_ap"])

        for epoch in range(1, EPOCHS + 1):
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

            writer.writerow([epoch, loss.item(), val_auc, val_ap])  # .item() — avoids the EMB-03 UserWarning

            if epoch % CHECKPOINT_EVERY == 0 or epoch == EPOCHS:
                print(f"Epoch {epoch:04d} | loss {loss:.4f} | val_auc {val_auc:.4f} | val_ap {val_ap:.4f}")
                torch.save(encoder.state_dict(), os.path.join(MODEL_DIR, "gat_final.pt"))

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save(encoder.state_dict(), os.path.join(MODEL_DIR, "gat_best.pt"))

    encoder.load_state_dict(torch.load(os.path.join(MODEL_DIR, "gat_best.pt")))
    encoder.eval()
    with torch.no_grad():
        full_data = data.to(device)
        final_z = encoder(full_data.x, full_data.edge_index).cpu()

    torch.save(final_z, EMBED_OUT)
    print(f"\nSaved final embeddings: {tuple(final_z.shape)} -> {EMBED_OUT}")
    print(f"Best val AUC: {best_val_auc:.4f}")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()
