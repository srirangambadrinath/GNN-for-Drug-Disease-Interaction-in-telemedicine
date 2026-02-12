import sys
import subprocess
import platform

def install(package):
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    except subprocess.CalledProcessError:
        print(f"Failed to install {package}")

def install_ignore_error(cmd):
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError:
        print(f"Command failed: {cmd}")

def get_torch_version():
    try:
        import torch
        return torch.__version__
    except ImportError:
        return None

def main():
    print("Checking dependencies...")
    
    # 1. Install core data libraries explicitly first
    print("Installing core libraries...")
    install("numpy")
    install("pandas")
    install("scikit-learn")
    install("requests")
    install("rdflib")
    install("tqdm")
    install("matplotlib")
    install("seaborn")
    
    # 2. Check/Install Torch CPU
    torch_ver = get_torch_version()
    if not torch_ver:
        print("Installing PyTorch (CPU)...")
        install_ignore_error([sys.executable, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
        torch_ver = get_torch_version()
    
    if torch_ver:
        print(f"Detected PyTorch version: {torch_ver}")
        
        # 3. Install PyTorch Geometric dependencies
        if "+cpu" not in torch_ver:
            url_ver = torch_ver + "+cpu"
        else:
            url_ver = torch_ver
            
        wheel_url = f"https://data.pyg.org/whl/torch-{url_ver}.html"
        print(f"PyG Wheel URL: {wheel_url}")
        
        pyg_packages = ["torch_scatter", "torch_sparse", "torch_cluster", "torch_spline_conv"]
        print("Installing PyG dependencies...")
        
        # Try installing with -f link
        cmd = [sys.executable, "-m", "pip", "install"] + pyg_packages + ["-f", wheel_url]
        install_ignore_error(cmd)
        
        # Install main PyG
        install("torch_geometric")

    else:
        print("Error: PyTorch could not be installed.")

    # 4. Install requirements.txt (ignore errors as we installed most things)
    print("Installing requirements.txt...")
    install_ignore_error([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    
    print("Dependency installation attempt complete.")

if __name__ == "__main__":
    main()
