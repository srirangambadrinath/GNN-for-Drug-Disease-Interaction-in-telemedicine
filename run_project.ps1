# Check if venv exists, if not create it
if (!(Test-Path "venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv venv
}

# Activate venv
Write-Host "Activating virtual environment..."
.\venv\Scripts\activate

# Install dependencies using python script for better logic
Write-Host "Installing/Verifying Dependencies..."
python install_dependencies.py

# Run the main application
Write-Host "Running GNN Drug-Disease Prediction System..."
python gnn_drug_disease_prediction.py

Write-Host "Done."
