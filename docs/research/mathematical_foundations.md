# Mathematical foundations

## Directed financial graphs

Let \(G_t=(V_t,E_t,X_t,A_t)\) be the graph visible at cutoff \(t\). Set \(A_{ij}=1\) when there is a payment edge from \(j\) to \(i\), so \(AH\) aggregates incoming representations. An undirected adjacency satisfies \(A=A^\top\). The row degree matrix has \(D_{ii}=\sum_j A_{ij}\). The combinatorial Laplacian of an undirected graph is \(D-A\). Weak components use paths after ignoring direction. Strong components require directed paths both ways. Degree, closeness, and betweenness summarize different notions of centrality. A \(k\)-hop neighborhood consists of vertices reachable in at most \(k\) edges under the declared direction convention. ARGUS retains directed payment edges and extracts bounded one-hop neighborhoods in both directions.

A heterogeneous graph indexes adjacency by relation \(A_r\). A relation-aware extension can compute \(\sigma(\sum_r D_r^{-1} A_r H W_r)\), with normalized relation neighborhoods and a separate self-transform. Entity graphs would require actual account or wallet identifiers. Relation-aware aggregation and hierarchical pooling are planned extensions.

## Implemented graph model code

With self-loops \(\widetilde A=A+I\), the symmetric-degree GCN update is \(H^{(l+1)}=\sigma(\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}H^{(l)}W_l)\). For the directed Elliptic input, PyG sends source-to-target messages with degree weights. The undirected spectral interpretation relies on a symmetric graph. GraphSAGE combines a learned root transform with a learned transform of the mean incoming neighbor vector. GAT learns positive attention weights summing to one over incoming neighbors including the self-loop and uses a weighted sum. [Kipf and Welling](https://arxiv.org/abs/1609.02907) · [Hamilton et al.](https://arxiv.org/abs/1706.02216) · [Veličković et al.](https://arxiv.org/abs/1710.10903)

The temporal encoder computes \(m_s=|V_s|^{-1}\sum_{i\in V_s}h_{si}\) for earlier snapshots in a bounded window. A GRU over \((m_{t-L},\dots,m_{t-1})\) produces a shared context \(c_t\). The head maps the current node embedding and prior context to a logit. Fusion adds a learned feature projection and fits the concatenated head end to end. Snapshot context belongs to the graph sequence. Event-based memory, learned time encodings, and graph-level classification require separate evaluations. [Rossi et al., event-driven context](https://arxiv.org/abs/2006.10637)

## Optimization and imbalance

Given label \(y\) and predicted probability \(p\), weighted BCE is \(-w_1 y\log p-(1-y)\log(1-p)\), where \(w_1=N_0/N_1\) uses training labels. Focal loss adds \((1-p_t)^2\), where \(p_t=p\) on positives and \(1-p\) on negatives. Graph training uses AdamW and gradient clipping. The optimizer estimates first and second gradient moments and decouples weight decay. Fixed epochs are configured today. Early stopping, learning-rate schedules, and controlled hyperparameter optimization are pending. Accuracy can be high when the classifier misses almost every rare positive. Precision-recall curves and fixed review budgets expose the tradeoff.

## Anomaly, calibration, and adaptation

Isolation Forest uses expected partition path length to rank isolated records. Autoencoder error is mean squared reconstruction residual on training-standardized attributes. ARGUS maps both anomaly scores to empirical percentiles against training scores. A percentile describes relative novelty. Embedding-space density and one-class boundaries are prospective comparisons.

The optional fusion novelty feature is the log of one plus the node's mean squared standardized column value, with standardization fitted on training observations. Its contribution is learned jointly in the supervised head. In the masked-feature research extension, an encoder and temporary decoder minimize squared reconstruction error at randomly hidden coordinates. This uses training snapshots only and does not use the node labels. The decoder is discarded before the limited-label supervised run. Label subsampling retains a seeded subset within each class and preserves the validation population.

Platt scaling fits \(\sigma(a\log(p/(1-p))+b)\) on designated validation labels. Entropy \(-[p\log p+(1-p)\log(1-p)]/\log2\) reflects uncertainty about the binary output under that probability model. It does not estimate uncertainty from parameter or dataset shift. Brier score is the average squared probability error. ECE aggregates the weighted discrepancy between confidence and outcome frequency across bins. Temperature scaling, isotonic fits, ensembles, and MC dropout remain comparisons to evaluate.

The replay monitor uses KS distance \(\sup_z|F_{ref}(z)-F_{cur}(z)|\) as a distribution statistic. Feature and degree shifts are potential covariate shifts, differing from prior shift in \(P(Y)\) or changes in \(P(Y|X)\). Delayed verified labels are used only after the simulated availability boundary. Historical gates check forgetting, and replay mixes historical labeled observations with newly eligible training data. Correlated observations and repeated tests limit interpretation of KS alerts.
