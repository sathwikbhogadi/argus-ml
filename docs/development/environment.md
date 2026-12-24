# Environment audit

Measured on 2026-12-22 in the Windows shell.

| Check | Observed |
|---|---|
| OS | 64-bit Windows NT 10.0.26300 |
| CPU | Intel Core i5-13450HX, 16 logical processors |
| RAM | 16,873,545,728 bytes visible, 3,968,098,304 bytes available |
| Storage | 237,650,317,312 bytes available on C: |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB total, 5,920 MiB free at first probe |
| Driver | 617.71, reports CUDA driver capability 13.4 |
| CUDA Toolkit | nvcc absent from PATH |
| Python | 3.11.9, pip 24.0. Python 3.13.14 also installed locally |
| CPU tensor check | NumPy 2.4.6 matrix product produced [[2,3],[6,11]], sum 22 |
| PyTorch CPU and CUDA | Passed in project .venv with torch 2.9.1+cu126. Both float32 matrix operations produced sum 22 |
| PyG | 2.8.1 available from the Python 3.11 installation and importable in project .venv. CUDA fixture GCN, GraphSAGE, GAT, temporal and fusion runs completed |
| PyTorch wheel access | HTTPS connection failed with WinError 10013. A matching wheel in the existing local pip cache supported offline installation |
| XGBoost | 3.3.0 under local Python 3.13.14, verified through a three-seed CPU fixture benchmark |
| Other software | Node 24.18.0, npm 11.16.0, Docker client 29.6.2. Docker daemon pipe unavailable |

The profile root could neither be listed nor written. Documents was readable and writable. No existing ARGUS directory was found in the inspected Documents, Desktop, or Downloads paths. ARGUS was created in Documents/argus.

The installation scripts select PyTorch 2.12.1 from explicit CPU or CUDA 12.6 indexes. The locally exercised CUDA wheel was 2.9.1 for Windows CPython 3.11, recovered from the existing pip cache. The driver reports support up to CUDA 13.4 while PyTorch packages the 12.6 runtime. The editable project package installed successfully. PyG basic layers use PyTorch without requiring sampling extensions. [Official wheel index](https://download.pytorch.org/whl/cu126/torch/) · [PyG installation and extension matrix](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)

Use gpu_6gb on this laptop once CUDA passes. Keep graph snapshots on CPU until needed, use bounded temporal history, and run one experiment at a time while available RAM is low. Profile memory before scaling. Host software and drivers were left as installed.
