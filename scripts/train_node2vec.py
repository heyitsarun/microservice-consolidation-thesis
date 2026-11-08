"""
Train node2vec (structure-only) embeddings on the consolidation-thesis
service graph — an ablation against GraphSAGE/GAT (EMB-03/04). node2vec
uses ONLY graph topology via biased random walks + skip-gram with negative
sampling; it has no mechanism to consume the 18-dim node features those
methods use — that's the point of the ablation, not an oversight.

Walks run on a SYMMETRIZED (undirected) copy of edge_index — node2vec is
designed for undirected graphs, and with ~25% of nodes having zero
out-degree in this directed graph, directed-only walks would get stuck
immediately at those nodes. This symmetrization is local to the walk
sampler only; it does not touch the graph object or any other pipeline
stage (GraphSAGE/GAT keep the directed edges as-is).

Note: unlike EMB-03/04's GAE objective, there's no natural held-out
validation signal for a skip-gram walk objective — convergence here is
read from the training loss curve only, which is standard node2vec/
DeepWalk practice but weaker evidence than EMB-03/04's val_auc/val_ap.

Requires torch-cluster (PyG's random-walk sampler dependency) — if the
run fails on import, that's a missing optional dependency, not a bug here.

Loads data/processed/graph_data.pt (edge_index/num_nodes only — features
deliberately unused).
Saves:
    models/node2vec_final.pt                 (embedding table state_dict)
    data/processed/node2vec_embeddings.pt     (final [30639, 32] embeddings)
    logs/node2vec_training_log.csv            (per-epoch avg loss)

Usage (WSL terminal, not the Jupyter kernel):
    python3 scripts/train_node2vec.py
"""
import os
import sys
import csv
import torch
from torch_geometric.nn import Node2Vec
from torch_geometric.utils import to_undirected

DATA_PATH = "/home/arun_balachandran/microservice-thesis/notebooks/data/processed/graph_data.pt"
MODEL_DIR = "models"
LOG_DIR = "logs"
EMBED_OUT = "/home/arun_balachandran/microservice-thesis/notebooks/data/processed/node2vec_embeddings.pt"

EMBEDDING_DIM = 32     # matches GraphSAGE/GAT, for fair downstream comparison
WALK_LENGTH = 20
CONTEXT_SIZE = 10
WALKS_PER_NODE = 10
NUM_NEGATIVE_SAMPLES = 1
P = 1.0
Q = 1.0
EPOCHS = 100
LR = 0.01
BATCH_SIZE = 128
CHECKPOINT_EVERY = 10
SEEDED_RUN = "--seed" in sys.argv          # no flag = original frozen behaviour (SEED 42)
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if SEEDED_RUN else 42
SUFFIX = f"_seed{SEED}" if SEEDED_RUN else ""
if SEEDED_RUN:                              # never touch the frozen files
    MODEL_DIR = "models/seeds"
    LOG_DIR = "logs/seeds"
    EMBED_OUT = f"/home/arun_balachandran/microservice-thesis/notebooks/data/processed/seeds/node2vec{SUFFIX}_embeddings.pt"
    os.makedirs(os.path.dirname(EMBED_OUT), exist_ok=True)
    assert "seeds" in EMBED_OUT and "seeds" in MODEL_DIR and "seeds" in LOG_DIR


def main():
    torch.manual_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data = torch.load(DATA_PATH, weights_only=False)
    print(data)

    walk_edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    print(f"Directed edges: {data.edge_index.shape[1]:,} -> "
          f"undirected (for walks only): {walk_edge_index.shape[1]:,}")

    model = Node2Vec(
        walk_edge_index,
        embedding_dim=EMBEDDING_DIM,
        walk_length=WALK_LENGTH,
        context_size=CONTEXT_SIZE,
        walks_per_node=WALKS_PER_NODE,
        num_negative_samples=NUM_NEGATIVE_SAMPLES,
        p=P, q=Q,
        num_nodes=data.num_nodes,
        sparse=True,
    ).to(device)

    loader = model.loader(batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=LR)

    log_path = os.path.join(LOG_DIR, f"node2vec{SUFFIX}_training_log.csv")

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "avg_loss"])

        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss, n_batches = 0.0, 0
            for pos_rw, neg_rw in loader:
                optimizer.zero_grad()
                loss = model.loss(pos_rw.to(device), neg_rw.to(device))
                loss.backward()
                optimizer.step()
                total_loss += float(loss)
                n_batches += 1
            avg_loss = total_loss / n_batches

            writer.writerow([epoch, avg_loss])

            if epoch % CHECKPOINT_EVERY == 0 or epoch == EPOCHS:
                print(f"Epoch {epoch:04d} | avg_loss {avg_loss:.4f}")
                torch.save(model.state_dict(), os.path.join(MODEL_DIR, f"node2vec{SUFFIX}_final.pt"))

    model.eval()
    with torch.no_grad():
        final_z = model.embedding.weight.detach().cpu()

    torch.save(final_z, EMBED_OUT)
    print(f"\nSaved final embeddings: {tuple(final_z.shape)} -> {EMBED_OUT}")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()