with open("scripts/generate_nb05.py", "r", encoding="utf-8") as f:
    text = f.read()

# Replace the test loop pv, pd with t_pred_v, t_pred_d
old_loop = """            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pv, pd, _, _ = net(v_tok, tab, r_t, av, ad)
            t_pv.extend(pv.cpu().numpy())
            t_pd.extend(pd.cpu().numpy())"""

new_loop = """            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                t_pred_v, t_pred_d, _, _ = net(v_tok, tab, r_t, av, ad)
            t_pv.extend(t_pred_v.cpu().numpy())
            t_pd.extend(t_pred_d.cpu().numpy())"""

assert old_loop in text, "old_loop not found!"
text = text.replace(old_loop, new_loop)

# Also check training/val loops in Cell 6:
text = text.replace("pv, pd, _, _ = net(v_tok, tab, r_t, av, ad)\n                loss, _, _ = crit(pv, pd, yv, yd)",
                    "b_pv, b_pd, _, _ = net(v_tok, tab, r_t, av, ad)\n                loss, _, _ = crit(b_pv, b_pd, yv, yd)")
text = text.replace("v_pv.extend(pv.cpu().numpy())\n                v_pd.extend(pd.cpu().numpy())",
                    "v_pv.extend(b_pv.cpu().numpy())\n                v_pd.extend(b_pd.cpu().numpy())")

with open("scripts/generate_nb05.py", "w", encoding="utf-8") as f:
    f.write(text)

print("Replaced all remaining pv, pd variables in generate_nb05.py.")
