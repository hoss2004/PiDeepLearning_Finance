"""
Runner to execute notebooks/03_unimodal_deep_encoders.ipynb and
notebooks/04_rc_gmu_ablation_and_holdout.ipynb cell by cell with DRY_RUN=True.
"""

import sys
import os
import nbformat
from nbclient import NotebookClient

def run_notebook(nb_path):
    print(f"\n========================================================")
    print(f"EXECUTING NOTEBOOK: {nb_path}")
    print(f"========================================================")
    
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    # Set DRY_RUN = True in cell 1
    for cell in nb.cells:
        if cell.cell_type == "code" and "DRY_RUN = " in cell.source:
            cell.source = cell.source.replace("DRY_RUN = False", "DRY_RUN = True")
            print("  --> Injected DRY_RUN = True into code cell")
            break

    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    client.execute()
    print(f"--> Successfully executed all cells in {nb_path} with exit code 0!")

if __name__ == "__main__":
    run_notebook("notebooks/03_unimodal_deep_encoders.ipynb")
    run_notebook("notebooks/04_rc_gmu_ablation_and_holdout.ipynb")
