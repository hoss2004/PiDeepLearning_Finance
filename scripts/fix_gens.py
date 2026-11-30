for path in ["scripts/generate_nb03.py", "scripts/generate_nb04.py"]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # We want raw strings or escaped newlines in python code snippets
    # specifically print("\n=== ...") when written into a triple-quoted python string became print("<actual newline>=== ...")
    lines = text.split("\n")
    fixed_lines = []
    for l in lines:
        if l.strip() == 'print("':
            # It was split across lines!
            continue
        fixed_lines.append(l)
    
    # Let's do regex replacement: print\("[\r\n]+
    import re
    text = re.sub(r'print\("[\r\n]+===', r'print("\\n===', text)
    text = re.sub(r'print\("[\r\n]+--->', r'print("\\n--->', text)
    
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

print("Fixed generators successfully.")
