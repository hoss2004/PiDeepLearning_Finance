# peek.py
import json, sys
d = json.load(open(f"data/extracted/{sys.argv[1] if len(sys.argv) > 1 else '2026-10-27'}.json", encoding="utf-8"))
r = d["p22"]["rows"]
print(len([x for x in r if x["row_type"] == "stock"]), "stock rows |",
      len([x for x in r if x["row_type"] == "sector_subtotal"]), "sector subtotals |",
      len([x for x in r if x["row_type"] == "total"]), "total row")
print("p2:", d["p2"])
print("p7:", d["p7"]["groups"])
print("first stock:", json.dumps([x for x in r if x["row_type"] == "stock"][0], ensure_ascii=False))