with open("scripts/generate_nb05.py", "r", encoding="utf-8") as f:
    text = f.read()

# Replace global pd leakage
text = text.replace("pv, pd, dv, dd = sample_head(dummy_h, dummy_av, dummy_ad)",
                    "pv_dummy, pd_dummy, dv_dummy, dd_dummy = sample_head(dummy_h, dummy_av, dummy_ad)")
text = text.replace("assert torch.allclose(pd, dummy_ad, atol=1e-6)",
                    "assert torch.allclose(pd_dummy, dummy_ad, atol=1e-6)")
text = text.replace("pv, pd, attn_w, delta_v = net(r_tok, tab, r_t, av, ad)",
                    "pv_res, pd_res, attn_w, delta_v = net(r_tok, tab, r_t, av, ad)")
text = text.replace("prob_dd = float(calib.predict_proba(pd.numpy().reshape(-1, 1))[0, 1])",
                    "prob_dd = float(calib.predict_proba(pd_res.numpy().reshape(-1, 1))[0, 1])")
text = text.replace("_, pd, _, _ = ca_net(r_tok.to(device), tab.to(device), r_t.to(device), av.to(device), ad.to(device))",
                    "_, pd_ca, _, _ = ca_net(r_tok.to(device), tab.to(device), r_t.to(device), av.to(device), ad.to(device))")
text = text.replace("ca_logits.extend(pd.cpu().numpy())",
                    "ca_logits.extend(pd_ca.cpu().numpy())")

with open("scripts/generate_nb05.py", "w", encoding="utf-8") as f:
    f.write(text)

print("Renamed pd variable occurrences in generate_nb05.py.")
