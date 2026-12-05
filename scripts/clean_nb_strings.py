import nbformat

for path in ['notebooks/03_unimodal_deep_encoders.ipynb', 'notebooks/04_rc_gmu_ablation_and_holdout.ipynb']:
    nb = nbformat.read(path, as_version=4)
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == 'code':
            # Replace actual newlines inside double-quoted string literals with \n
            # Let's inspect line by line:
            lines = cell.source.splitlines()
            new_lines = []
            in_multiline = False
            for line in lines:
                # If a line ends with an unclosed single or double quote that is NOT triple quotes:
                # specifically print("\n or print(f"\n
                if line == 'print("' or line == 'print(f"':
                    # It was split!
                    new_lines.append(line + '\\n')
                else:
                    new_lines.append(line)
            
            src = "\n".join(new_lines)
            # More general fix: replace any literal newline in `print("` or `print(f"`
            import re
            src = re.sub(r'print\("[\r\n]+', r'print("\\n', src)
            src = re.sub(r'print\(f"[\r\n]+', r'print(f"\\n', src)
            src = re.sub(r'print\(\"\\n[\r\n]+', r'print("\\n', src)
            src = re.sub(r'print\(f\"\\n[\r\n]+', r'print(f"\\n', src)
            src = src.replace('print("\n', 'print("\\n')
            src = src.replace('print(f"\n', 'print(f"\\n')
            cell.source = src
            
    nbformat.write(nb, path)

print("Rewrote notebooks.")
