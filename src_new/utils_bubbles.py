# Reproducibility utility: seeds Python, NumPy, PyTorch, and HuggingFace for deterministic experiment runs.
import os
import torch
import numpy as np
import random
from transformers import set_seed
    

def seed_everything(seed: int):
    """
    Sets the seed for reproducibility across Python, NumPy, and PyTorch (CPU and GPU).
    This function is called once per experiment run (using expmnt_num as seed).
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Hugging Face's built-in utility
    set_seed(seed) 
    
    # PyTorch specifics (manual setting often required for full determinism)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Enable deterministic settings
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
