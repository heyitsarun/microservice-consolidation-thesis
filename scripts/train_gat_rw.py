"""
Train an unsupervised GAT encoder with a RANDOM-WALK co-occurrence objective
on the consolidation-thesis service graph. EMB-10. Same recipe as
scripts/train_graphsage_rw.py (EMB-09) — only the encoder differs, taken
unchanged from scripts/train_gat.py (EMB-04): GATConv 4 heads concat -> 64
total, then 1 head -> 32, ELU between.

Positive pairs: nodes co-occurring in random walks (same Node2Vec sampler and
walk settings as EMB-05, on the symmetrised TRAIN edges). Negatives: random
nodes. Loss as in PyG Node2Vec.loss, computed on GNN-encoder outputs.

Command-line flags (each changes the output names via TAG):
    --undirected     message passing on a symmetrised graph
    --id-embed       learnable 32-dim per-node vector concatenated to the inputs
    --epochs N       number of epochs (default 100; extend if the convergence gate fails)
Recommended recipe (matches the best GraphSAGE variant):
    python3 scripts/train_gat_rw.py --undirected --id-embed

Link-prediction val AUC/AP on the same held-out edges as EMB-03/04 is logged as
a DIAGNOSTIC only; the final-epoch weights are used; nothing is tuned against
downstream clustering quality.

Saves (TAG-dependent):
    models/<TAG>_final.pt                  (encoder state_dict, final epoch)
    models/<TAG>_idemb.pt                  (ID-embedding state_dict, only with --id-embed)
    data/processed/<TAG>_embeddings.pt     (final [30639, OUT_DIM])
    logs/<TAG>_training_log.csv            (epoch, loss, val_auc, val_ap)

Usage (WSL terminal, not the Jupyter kernel).
"""
import os
import csv
import sys
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GAE, Node2Vec
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import to_undirected

UNDIRECTED_MP = "--undirected" in sys.argv
ID_EMBED = "--id-embed" in sys.argv
EPOCHS = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 100
TAG = ("gat_rw"
       + ("_undirected" if UNDIRECTED_MP else "")
       + ("_idemb" if ID_EMBED else ""))

DATA_PATH = "/home/arun_balachandran/microservice-thesis/notebooks/data/processed/graph_data.pt"
MODEL_DIR = "models"
LOG_DIR = "logs"
EMBED_OUT = f"/home/arun_balachandran/microservice-thesis/notebooks/data/processed/{TAG}_embeddings.pt"

HIDDEN_DIM = 64
OUT_DIM = 32
HEADS = 4
ID_DIM = 32
LR = 0.01
CHECKPOINT_EVERY = 10
BATCH_SIZE = 1024          # start nodes per step
WALK_LENGTH = 20           # same as EMB-05 / EMB-09
CONTEXT_SIZE = 10
WALKS_PER_NODE = 10
NUM_NEGATIVE_SAMPLES = 1
P = 1.0
Q = 1.0
VAL_RATIO = 0.05           # same split settings as EMB-03/04
TEST_RATIO = 0.10
SEEDED_RUN = "--seed" in sys.argv          # no flag = original frozen behaviour (SEED 42)
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if SEEDED_RUN else 42
if SEEDED_RUN:                              # never touch the frozen files
    TAG = f"{TAG}_seed{SEED}"
    MODEL_DIR = "models/seeds"
    LOG_DIR = "logs/seeds"
    EMBED_OUT = f"/home/arun_balachandran/microservice-thesis/notebooks/data/processed/seeds/{TAG}_embeddings.pt"
    os.makedirs(os.path.dirname(EMBED_OUT), exist_ok=True)
    assert "seeds" in EMBED_OUT and "seeds" in MODEL_DIR and "seeds" in LOG_DIR
EPS = 1e-15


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


def rw_loss(z, pos_rw, neg_rw):
    """Same form as torch_geometric Node2Vec.loss, with z from the GNN encoder."""
    def score(rw):
        start, rest = rw[:, 0], rw[:, 1:].contiguous()
        h_start = z[start].view(rw.size(0), 1, -1)
        h_rest = z[rest.view(-1)].view(rw.size(0), rest.size(1), -1)
        return (h_start * h_rest).sum(dim=-1).view(-1)

    pos_loss = -torch.log(torch.sigmoid(score(pos_rw)) + EPS).mean()
    neg_loss = -torch.log(1 - torch.sigmoid(score(neg_rw)) + EPS).mean()
    return pos_loss + neg_loss


def main():
    torch.manual_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"TAG={TAG} | undirected_mp={UNDIRECTED_MP} | id_embed={ID_EMBED} | epochs={EPOCHS}")

    data = torch.load(DATA_PATH, weights_only=False)
    print(data)

    # identical call/arguments/seed order as train_gat.py -> same held-out edges
    transform = RandomLinkSplit(
        num_val=VAL_RATIO, num_test=TEST_RATIO,
        is_undirected=False,
        add_negative_train_samples=False, neg_sampling_ratio=1.0,
    )
    train_data, val_data, test_data = transform(data)
    print(f"train edges: {train_data.edge_index.shape[1]:,} | "
          f"val pos/neg labels: {int(val_data.edge_label.numel()):,}")
    train_data, val_data = train_data.to(device), val_data.to(device)

    def mp_edges(edge_index):
        return to_undirected(edge_index, num_nodes=data.num_nodes) if UNDIRECTED_MP else edge_index

    train_mp = mp_edges(train_data.edge_index)

    # walk sampler: CPU, symmetrised TRAIN edges; its own embedding table is unused
    walk_edges = to_undirected(train_data.edge_index.cpu(), num_nodes=data.num_nodes)
    sampler = Node2Vec(
        walk_edges, embedding_dim=OUT_DIM, walk_length=WALK_LENGTH,
        context_size=CONTEXT_SIZE, walks_per_node=WALKS_PER_NODE,
        num_negative_samples=NUM_NEGATIVE_SAMPLES, p=P, q=Q,
        num_nodes=data.num_nodes,
    )
    loader = sampler.loader(batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    in_dim = data.num_node_features + (ID_DIM if ID_EMBED else 0)
    encoder = GATEncoder(in_dim, HIDDEN_DIM, OUT_DIM, heads=HEADS)
    id_emb = torch.nn.Embedding(data.num_nodes, ID_DIM).to(device) if ID_EMBED else None
    model = GAE(encoder).to(device)   # GAE wrapper only for .encode/.test (same val code as EMB-03/04)
    params = list(model.parameters()) + (list(id_emb.parameters()) if ID_EMBED else [])
    optimizer = torch.optim.Adam(params, lr=LR)
    print(f"trainable parameters: {sum(p.numel() for p in params):,}")

    def node_inputs(x):
        return torch.cat([x, id_emb.weight], dim=1) if ID_EMBED else x

    log_path = os.path.join(LOG_DIR, f"{TAG}_training_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "val_auc", "val_ap"])

        for epoch in range(1, EPOCHS + 1):
            model.train()
            total, n_batches = 0.0, 0
            for pos_rw, neg_rw in loader:
                optimizer.zero_grad()
                z = model.encode(node_inputs(train_data.x), train_mp)
                loss = rw_loss(z, pos_rw.to(device), neg_rw.to(device))
                loss.backward()
                optimizer.step()
                total += loss.item()
                n_batches += 1
            avg_loss = total / n_batches

            model.eval()
            with torch.no_grad():
                z = model.encode(node_inputs(train_data.x), train_mp)
                pos_edge = val_data.edge_label_index[:, val_data.edge_label == 1]
                neg_edge = val_data.edge_label_index[:, val_data.edge_label == 0]
                val_auc, val_ap = model.test(z, pos_edge, neg_edge)

            writer.writerow([epoch, avg_loss, val_auc, val_ap])

            if epoch % CHECKPOINT_EVERY == 0 or epoch == EPOCHS:
                print(f"Epoch {epoch:04d} | loss {avg_loss:.4f} | val_auc {val_auc:.4f} | val_ap {val_ap:.4f}")
                torch.save(encoder.state_dict(), os.path.join(MODEL_DIR, f"{TAG}_final.pt"))
                if ID_EMBED:
                    torch.save(id_emb.state_dict(), os.path.join(MODEL_DIR, f"{TAG}_idemb.pt"))

    # final embeddings: FULL graph, final-epoch weights
    model.eval()
    with torch.no_grad():
        full = data.to(device)
        final_z = model.encode(node_inputs(full.x), mp_edges(full.edge_index)).cpu()

    torch.save(final_z, EMBED_OUT)
    print(f"\nSaved final embeddings: {tuple(final_z.shape)} -> {EMBED_OUT}")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()