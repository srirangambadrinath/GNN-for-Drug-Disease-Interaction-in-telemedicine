#!/usr/bin/env python
"""
Quick Setup Script for GNN Drug-Disease Interaction Prediction System
Handles dependency installation, environment verification, and system initialization
"""

import sys
import os
import subprocess
import platform
from pathlib import Path


class SetupManager:
    """Manages installation and setup process"""
    
    def __init__(self):
        self.os_type = platform.system()
        self.python_version = sys.version_info
        self.workspace_path = Path(__file__).parent
        
    def check_python_version(self):
        """Verify Python 3.8+"""
        print("\n" + "="*80)
        print("1. Checking Python Version")
        print("="*80)
        
        if self.python_version.major < 3 or self.python_version.minor < 8:
            print(f"✗ Python 3.8+ required, found {self.python_version.major}.{self.python_version.minor}")
            print("  Install from: https://www.python.org/downloads/")
            sys.exit(1)
        
        print(f"✓ Python {self.python_version.major}.{self.python_version.minor} OK")
        return True
    
    def check_pip(self):
        """Verify pip is available"""
        print("\n" + "="*80)
        print("2. Checking pip")
        print("="*80)
        
        try:
            result = subprocess.run([sys.executable, '-m', 'pip', '--version'],
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✓ {result.stdout.strip()}")
                return True
        except Exception as e:
            print(f"✗ pip not found: {e}")
            sys.exit(1)
    
    def check_virtualenv(self):
        """Check if in virtual environment"""
        print("\n" + "="*80)
        print("3. Virtual Environment Check")
        print("="*80)
        
        in_venv = hasattr(sys, 'real_prefix') or (
            hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
        )
        
        if in_venv:
            print(f"✓ Running in virtual environment: {sys.prefix}")
        else:
            print("⚠ Not in virtual environment")
            print("\nRecommended: Create virtual environment")
            print(f"  {sys.executable} -m venv venv")
            if self.os_type == "Windows":
                print("  venv\\Scripts\\activate")
            else:
                print("  source venv/bin/activate")
        
        return in_venv
    
    def install_dependencies(self):
        """Install required packages"""
        print("\n" + "="*80)
        print("4. Installing Dependencies")
        print("="*80)
        
        req_file = self.workspace_path / 'requirements.txt'
        
        if not req_file.exists():
            print(f"✗ requirements.txt not found at {req_file}")
            return False
        
        print(f"Installing from: {req_file}\n")
        
        try:
            # First upgrade pip
            print("Upgrading pip...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'])
            print("✓ pip upgraded\n")
            
            # Install requirements
            print("Installing packages (this may take 5-10 minutes)...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', str(req_file)])
            print("\n✓ Dependencies installed successfully")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Installation failed: {e}")
            print("\nTroubleshooting:")
            print("1. Try upgrading pip: python -m pip install --upgrade pip")
            print("2. Try installing PyTorch separately:")
            print("   python -m pip install torch torchvision torchaudio")
            print("3. For PyG, follow: https://pytorch-geometric.readthedocs.io/")
            return False
    
    def check_cuda(self):
        """Check for CUDA availability"""
        print("\n" + "="*80)
        print("5. GPU Support (Optional)")
        print("="*80)
        
        try:
            import torch
            if torch.cuda.is_available():
                print(f"✓ CUDA available")
                print(f"  Device: {torch.cuda.get_device_name(0)}")
                print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
                return True
            else:
                print("⚠ CUDA not available - will use CPU")
                print("  For GPU support, install CUDA:")
                print("  https://developer.nvidia.com/cuda-downloads")
                return False
        except ImportError:
            print("⚠ PyTorch not yet installed (will be after step 4)")
            return None
    
    def verify_installation(self):
        """Verify all packages imported successfully"""
        print("\n" + "="*80)
        print("6. Verifying Installation")
        print("="*80)
        
        packages = {
            'torch': 'PyTorch',
            'torch_geometric': 'PyTorch Geometric',
            'pandas': 'Pandas',
            'numpy': 'NumPy',
            'sklearn': 'Scikit-learn',
            'requests': 'Requests',
            'rdflib': 'RDFlib',
        }
        
        optional_packages = {
            'neo4j': 'Neo4j Driver',
        }
        
        all_good = True
        
        for module, name in packages.items():
            try:
                __import__(module)
                print(f"✓ {name}")
            except ImportError:
                print(f"✗ {name} - missing or failed to import")
                all_good = False
        
        print("\nOptional packages:")
        for module, name in optional_packages.items():
            try:
                __import__(module)
                print(f"✓ {name}")
            except ImportError:
                print(f"⚠ {name} - not installed (needed for Neo4j integration)")
        
        return all_good
    
    def create_directories(self):
        """Create necessary directories"""
        print("\n" + "="*80)
        print("7. Setting Up Directory Structure")
        print("="*80)
        
        dirs = [
            'logs',
            'checkpoints',
            'results',
            'data',
        ]
        
        for dir_name in dirs:
            dir_path = self.workspace_path / dir_name
            dir_path.mkdir(exist_ok=True)
            print(f"✓ {dir_path}/")
    
    def test_basic_functionality(self):
        """Run basic test to ensure everything works"""
        print("\n" + "="*80)
        print("8. Testing Basic Functionality")
        print("="*80)
        
        try:
            import torch
            import torch_geometric
            from pathlib import Path
            
            # Test imports
            print("Testing imports...")
            test_dir = self.workspace_path / 'gnn_drug_disease_prediction.py'
            
            if test_dir.exists():
                print(f"✓ Main module found at {test_dir}")
                
                # Try importing the main module
                import importlib.util
                spec = importlib.util.spec_from_file_location(
                    "gnn_module", 
                    test_dir
                )
                
                # Don't actually run, just check syntax
                with open(test_dir, 'r') as f:
                    compile(f.read(), str(test_dir), 'exec')
                
                print("✓ Module syntax valid")
            else:
                print(f"✗ Main module not found")
                return False
            
            # Test PyTorch
            print("\nTesting PyTorch...")
            x = torch.randn(10)
            print(f"✓ PyTorch working (tensor shape: {x.shape})")
            
            # Test PyG
            print("\nTesting PyTorch Geometric...")
            from torch_geometric.data import Data
            data = Data(x=torch.randn(10, 3))
            print(f"✓ PyG working (graph nodes: {data.num_nodes})")
            
            print("\n✓ All basic tests passed!")
            return True
            
        except Exception as e:
            print(f"\n✗ Test failed: {e}")
            return False
    
    def print_next_steps(self):
        """Print instructions for next steps"""
        print("\n" + "="*80)
        print("SETUP COMPLETE - NEXT STEPS")
        print("="*80)
        
        print("""
1. RUN THE COMPLETE SYSTEM:
   
   python gnn_drug_disease_prediction.py
   
   This will build and train the GNN model in ~5-10 minutes.

2. CHECK THE RESULTS:
   
   - Console will show:
     * Dataset statistics
     * Graph structure
     * Training progress
     * Model performance metrics
     * Telemedicine clinic simulations
     * Neo4j export (if available)

3. FOR DETAILED DOCUMENTATION:
   
   - README.md: Complete project overview
   - EXAMPLES.md: 10 practical usage examples
   - config.py: Configuration and customization guide

4. OPTIONAL: SET UP NEO4J FOR GRAPH QUERIES
   
   docker run -d \\
     -p 7687:7687 \\
     -p 7474:7474 \\
     -e NEO4J_AUTH=neo4j/password \\
     neo4j:latest
   
   Then access at: http://localhost:7474

5. FOR REST API INTEGRATION:
   
   - See EXAMPLES.md: "Example 5: Flask REST API"
   - Deploy with Flask/FastAPI to your telemedicine platform

6. FOR CUSTOM DATASETS:
   
   - See EXAMPLES.md: "Example 7: Train with custom data"
   - Replace synthetic data with your own drug-disease interactions

7. MONITORING & LOGGING:
   
   - Check logs/ directory for prediction logs
   - See config.py: MONITORING_CONFIG for setup

TROUBLESHOOTING:
   
   If you encounter issues:
   - Check workspace structure
   - Verify all dependencies: pip list
   - Run: python -m py_compile gnn_drug_disease_prediction.py
   - Check README.md troubleshooting section
""")
    
    def run_setup(self):
        """Execute full setup process"""
        print("\n" + "="*80)
        print("GNN DRUG-DISEASE INTERACTION PREDICTION SYSTEM")
        print("Setup & Installation")
        print("="*80)
        print(f"OS: {self.os_type}")
        print(f"Python: {self.python_version.major}.{self.python_version.minor}.{self.python_version.micro}")
        print(f"Workspace: {self.workspace_path}")
        
        # Run all checks
        self.check_python_version()
        self.check_pip()
        in_venv = self.check_virtualenv()
        
        if not in_venv:
            response = input("\nContinue without virtual environment? (y/n): ")
            if response.lower() != 'y':
                print("Please create and activate virtual environment first")
                sys.exit(1)
        
        # Install dependencies
        if not self.install_dependencies():
            print("\n✗ Installation of core dependencies failed")
            print("Please fix the errors above and try again")
            sys.exit(1)
        
        # Verify
        self.check_cuda()
        
        if not self.verify_installation():
            print("\n✗ Some packages failed to import")
            print("Please check the errors above")
            sys.exit(1)
        
        # Setup
        self.create_directories()
        
        # Test
        if not self.test_basic_functionality():
            print("\n⚠ Basic functionality test failed")
            print("But you may still be able to run the system")
        
        # Next steps
        self.print_next_steps()
        
        print("\n" + "="*80)
        print("✓ SETUP COMPLETE!")
        print("="*80)
        print("\nRun the following to start:")
        print("  python gnn_drug_disease_prediction.py")
        print("="*80 + "\n")


def main():
    """Main setup entry point"""
    try:
        setup = SetupManager()
        setup.run_setup()
    except KeyboardInterrupt:
        print("\n\n✗ Setup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Setup failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
