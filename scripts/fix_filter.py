with open("scripts/generate_nb05.py", "r", encoding="utf-8") as f:
    text = f.read()

old_filter = 'runs = [v["val_metrics"] for k, v in all_st5.items() if v.get("model_name") == m_name]'
new_filter = 'runs = [v["val_metrics"] for k, v in all_st5.items() if isinstance(v, dict) and v.get("model_name") == m_name]'

assert old_filter in text, "old_filter not found!"
text = text.replace(old_filter, new_filter)

with open("scripts/generate_nb05.py", "w", encoding="utf-8") as f:
    f.write(text)

print("Protected v.get against non-dict entries in generate_nb05.py.")
