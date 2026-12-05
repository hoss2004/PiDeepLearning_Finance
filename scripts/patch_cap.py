with open("scripts/generate_nb05.py", "r", encoding="utf-8") as f:
    text = f.read()

old_block = """if DRY_RUN:
    print("--> DRY RUN MODE ACTIVE: Capping dataset to 240 TRAIN + 96 VAL + 96 LOCKED_TEST rows (chronological)")
    N_SEEDS = 1
    MAX_EPOCHS = 2
    BATCH_SIZE = 32
    train_part = ml_df[ml_df["split"] == "TRAIN"].sort_values("Date").iloc[:240]
    val_part = ml_df[ml_df["split"] == "VAL"].sort_values("Date").iloc[:96]
    test_part = ml_df[ml_df["split"] == "LOCKED_TEST"].sort_values("Date").iloc[:96]
    ml_df = pd.concat([train_part, val_part, test_part]).reset_index(drop=True)"""

new_block = """if DRY_RUN:
    print("--> DRY RUN MODE ACTIVE: Capping to 120 unique TRAIN dates + 20 VAL dates + 20 TEST dates")
    N_SEEDS = 1
    MAX_EPOCHS = 2
    BATCH_SIZE = 64
    tr_dates = ml_df[ml_df["split"] == "TRAIN"]["Date"].drop_duplicates().sort_values().iloc[:120]
    va_dates = ml_df[ml_df["split"] == "VAL"]["Date"].drop_duplicates().sort_values().iloc[:20]
    te_dates = ml_df[ml_df["split"] == "LOCKED_TEST"]["Date"].drop_duplicates().sort_values().iloc[:20]
    train_part = ml_df[(ml_df["split"] == "TRAIN") & (ml_df["Date"].isin(tr_dates))]
    val_part = ml_df[(ml_df["split"] == "VAL") & (ml_df["Date"].isin(va_dates))]
    test_part = ml_df[(ml_df["split"] == "LOCKED_TEST") & (ml_df["Date"].isin(te_dates))]
    ml_df = pd.concat([train_part, val_part, test_part]).reset_index(drop=True)"""

assert old_block in text, "old_block not found!"
text = text.replace(old_block, new_block)
with open("scripts/generate_nb05.py", "w", encoding="utf-8") as f:
    f.write(text)
print("Updated capping block in generate_nb05.py successfully.")
