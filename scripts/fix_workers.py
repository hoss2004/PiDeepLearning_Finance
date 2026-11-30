import nbformat

for path in ['notebooks/03_unimodal_deep_encoders.ipynb', 'notebooks/04_rc_gmu_ablation_and_holdout.ipynb']:
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            # Use 0 workers if on Windows, 2 on Linux/Kaggle
            if 'NUM_WORKERS = 2' in cell.source:
                cell.source = cell.source.replace('NUM_WORKERS = 2', 'NUM_WORKERS = 0 if os.name == "nt" else 2')
    nbformat.write(nb, path)

print("Updated NUM_WORKERS to cross-platform safe logic.")
