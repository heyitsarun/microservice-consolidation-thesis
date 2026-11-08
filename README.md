# Data-driven microservice consolidation boundary identification

MSc Data Analytics thesis (National College of Ireland). Identifies candidate
microservice consolidation boundaries from call-graph data using graph neural
network embeddings and density-based clustering, evaluated against Louvain,
K-Means and a rule-based baseline.

## Data
- Alibaba microservices trace, cluster-trace-microservices-v2022 (call graph files):
  https://github.com/alibaba/clusterdata (not redistributed; place under data/raw/, which git ignores).
- TrainTicket: ground-truth partitions reconstructed from the authors' published images
  (notebooks/06_trainticket.ipynb; processed files notebooks/data/processed/tt_graph.json and tt_groundtruth.json).

## Environment
Python 3.14.4, PyTorch 2.11.0 (CUDA 12.8), PyTorch Geometric 2.8.1, pyg-lib 0.9.0.
requirements.txt is a full pip freeze; its header notes the build-specific wheels.
Hardware used: RTX 5070 Ti Laptop 12 GB, Intel Core Ultra 9 275HX (24 threads), WSL2.

## Layout
- scripts/    graph building and embedding training (run from the repo root, in a WSL/Linux terminal)
- notebooks/  01_eda, 02_graph_construction, 03_gnn_embeddings, 04_clustering,
              05_Evaluation & Analysis, 06_trainticket, 07_figures (run with notebooks/ as working directory)
- notebooks/data/processed/  graph, embeddings (SHA-256 in embeddings_manifest.json), cluster labels
- logs/       result tables saved by the analysis (CSV); *_v2 files supersede the coarser versions
- figures/, tables/  final figures (PDF and PNG, 300 dpi) and tables (CSV)

## Reproduce
1. Graph inputs from the raw traces (repo root):
   python3 scripts/build_graph_full.py <CallGraph dir> output_edges.csv
   python3 scripts/build_self_loop_stats.py <CallGraph dir> self_loop_stats.csv
2. Notebooks 01-03: exploratory analysis, graph construction, GNN setup.
   03 writes graph_data.pt, raw_features_embeddings.pt and embeddings_manifest.json.
3. Embeddings (repo root):
   python3 scripts/train_node2vec.py                              (optional --seed N)
   python3 scripts/train_graphsage.py
   python3 scripts/train_gat.py
   python3 scripts/train_graphsage_rw.py --undirected --id-embed  (final variant; also --degree-features)
   python3 scripts/train_gat_rw.py --undirected --id-embed        (optional --epochs N, --seed N)
   python3 scripts/sweep_embeddings.py                            (EMB-07 sweep, not adopted)
   --seed exists only on train_node2vec.py and train_gat_rw.py; seeded runs write under .../seeds/
   and never overwrite the frozen embeddings.
4. 04_clustering: HDBSCAN, DBSCAN, K-Means, Louvain and rule-based labels -> labels_*.npz
5. 05_Evaluation & Analysis: metrics, statistics, runtime benchmark; saves logs/*.csv and tables/*.csv
6. 06_trainticket: cross-validation on TrainTicket
7. 07_figures: rebuilds figures/ from logs/ only (set SAVE = True to rewrite the files)

Typical runtimes on the hardware above: embedding training about 100 s each,
clustering 0.3-17 s per method at full size.

## Paths
The training scripts contain absolute paths to the author's machine: DATA_PATH and
EMBED_OUT in every train_*.py script, the --seed overrides in train_node2vec.py and
train_gat_rw.py, and two output paths in sweep_embeddings.py. Edit these constants near the
top of each script before running elsewhere. MODEL_DIR and LOG_DIR are relative to the
working directory, so run the scripts from the repo root.

## Notes
- GAT-RW is not bit-reproducible on GPU; the frozen embeddings and their hashes are in the manifest.
- Louvain was evaluated on a 41-value resolution grid; the *_v2 tables use it.
- The seed 99 embeddings were used for timing only.
