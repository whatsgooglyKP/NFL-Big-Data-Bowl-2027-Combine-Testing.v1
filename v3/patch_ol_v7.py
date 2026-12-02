"""Patches v3/bdb2027_v3.ipynb for public notebook version 7 (12/02/2026): the OL cell now also recomputes the 2025 slide-drill
forensic checks (rookie-season snaps, older classes in 2025, slide-drill recording) and draws the 2-panel Figure 5 live.
Numbers elsewhere are unchanged. Run: python3 v3/patch_ol_v7.py"""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
nb = json.loads((HERE / "bdb2027_v3.ipynb").read_text())
code = (HERE / "ol_cell_v7.py").read_text().rstrip("\n")
assert nb["cells"][15]["source"] and "ol_table(pl, cr, pp, feat)" in "".join(nb["cells"][15]["source"])
nb["cells"][15]["source"] = code.split("\n"); nb["cells"][15]["source"] = [l + "\n" for l in nb["cells"][15]["source"][:-1]] + [nb["cells"][15]["source"][-1]]
top = "".join(nb["cells"][0]["source"])
a = top.index("3. **Offensive line.**"); b = top.index("4. **Defensive backs")
new = ("3. **Offensive line.** Peak acceleration in the 5-yard slide drill is the one drill that clears every check for fewer pressures allowed. It shows in the 2023 and 2024 classes "
       "(as rookies and again in 2025) but is flat for the 2025 class. Snaps and season do not explain it: the 2025 slide drill was recorded shorter (about 12 s against 16 s, half as many speed peaks), "
       "so it may not be the same instrument. Treat it as a live lead to re-test on 2026 rookies.\n")
top = top[:a] + new + top[b:]
nb["cells"][0]["source"] = top.split("\n"); nb["cells"][0]["source"] = [l + "\n" for l in nb["cells"][0]["source"][:-1]] + [nb["cells"][0]["source"][-1]]
nb["cells"][14]["source"] = ["## Offensive line: slide-drill acceleration and pressures allowed, and why 2025 is flat"]
for c in nb["cells"]:
    if c["cell_type"] == "code":
        assert c["metadata"].get("_kg_hide-input") is True and c["metadata"]["jupyter"]["source_hidden"] is True
(HERE / "bdb2027_v3.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("patched; code cells hidden:", sum(c["cell_type"] == "code" for c in nb["cells"]))
