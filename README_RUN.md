# How to Run GNN Drug-Disease Interaction Project

## Quick Start (Windows)

1.  **Right-click `run_project.ps1` and select "Run with PowerShell"**.
    - This will automatically creation a virtual environment, install dependencies, and run the project.

OR

1.  Open Terminal/PowerShell in this folder.
2.  Run:
    ```powershell
    .\run_project.ps1
    ```

## Manual Setup

If you prefer running commands yourself:

1.  **Create Environment**:
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```

2.  **Install Dependencies**:
    ```bash
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install torch-geometric
    pip install -r requirements.txt
    ```

3.  **Run Application**:
    ```bash
    python gnn_drug_disease_prediction.py
    ```

## Optional: Neo4j Database

To enable graph database features:
1.  Install and start Neo4j (or use Docker).
2.  Ensure it's running on `bolt://localhost:7687` with default credentials `neo4j/password`.
3.  The application will automatically connect if available. If not, it runs in "Simulation Mode" using internal data.

## Troubleshooting

-   **Import Errors**: Run `pip install -r requirements.txt` again.
-   **Torch Geometric Error**: If you see errors about `scatter` or `sparse`, run:
    ```bash
    pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.1.0+cpu.html
    ```
    (Replace `2.1.0` with your installed torch version: `python -c "import torch; print(torch.__version__)"`)
