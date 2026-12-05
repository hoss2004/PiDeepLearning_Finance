"""
Dry-run executor for notebooks/05_anchored_cross_attention_and_final_eval.ipynb
"""

import nbformat
from nbclient import NotebookClient

def run_dryrun_nb05():
    nb_path = "notebooks/05_anchored_cross_attention_and_final_eval.ipynb"
    print(f"Loading {nb_path} for dry run...")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    # Invert DRY_RUN flag in Cell 1
    found = False
    for cell in nb.cells:
        if cell.cell_type == "code" and "DRY_RUN = False" in cell.source:
            cell.source = cell.source.replace("DRY_RUN = False", "DRY_RUN = True")
            found = True
            print("  --> Injected DRY_RUN = True into Cell 1")
            break
    assert found, "Could not find DRY_RUN = False in notebook!"

    client = NotebookClient(nb, timeout=1200, kernel_name="python3")
    print("Executing all cells of Notebook 05 via NotebookClient...")
    client.execute()
    print("--> All cells executed successfully with exit code 0!")

if __name__ == "__main__":
    run_dryrun_nb05()
