"""Extract figures AND text tables from the executed notebook for GitHub Pages."""
import json
import base64
import os
import sys
import re

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

nb_path = "mlpaneldata_complete_tutorial_executed.ipynb"
img_dir = "docs/assets/img"
txt_dir = "docs/assets/tables"
os.makedirs(img_dir, exist_ok=True)
os.makedirs(txt_dir, exist_ok=True)

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

fig_idx = 0
txt_idx = 0

for ci, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell.get("source", []))

    for output in cell.get("outputs", []):
        # --- Images ---
        if output.get("output_type") in ("display_data", "execute_result"):
            data = output.get("data", {})
            if "image/png" in data:
                img_bytes = base64.b64decode(data["image/png"])
                path = os.path.join(img_dir, f"fig_{fig_idx:02d}.png")
                with open(path, "wb") as img_f:
                    img_f.write(img_bytes)
                print(f"  IMG: fig_{fig_idx:02d}.png ({len(img_bytes)//1024} KB)")
                fig_idx += 1

        # --- Text / Tables ---
        if output.get("output_type") == "stream":
            text = "".join(output.get("text", []))
            # Save if it looks like a table or test result
            has_table = any(k in text for k in ["|", "───", "═══", "───", "R²",
                           "RMSE", "p-value", "VIF", "ADF", "PRE-EST",
                           "POST-EST", "REGRESSION", "Model", "coef",
                           "Pooled", "Fixed", "Random", "Mundlak",
                           "Permutation", "Marginal", "Gradient"])
            if has_table and len(text.strip()) > 50:
                path = os.path.join(txt_dir, f"table_{txt_idx:02d}.txt")
                with open(path, "w", encoding="utf-8") as txt_f:
                    txt_f.write(text)
                # short preview
                preview = text.strip()[:80].replace("\n", " ")
                print(f"  TXT: table_{txt_idx:02d}.txt  |  {preview}...")
                txt_idx += 1

        # Also capture execute_result text (DataFrames)
        if output.get("output_type") == "execute_result":
            data = output.get("data", {})
            if "text/plain" in data:
                text = "".join(data["text/plain"])
                if len(text.strip()) > 80 and any(k in text for k in [
                        "count", "mean", "std", "min", "max", "|"]):
                    path = os.path.join(txt_dir, f"table_{txt_idx:02d}.txt")
                    with open(path, "w", encoding="utf-8") as txt_f:
                        txt_f.write(text)
                    preview = text.strip()[:80].replace("\n", " ")
                    print(f"  TXT: table_{txt_idx:02d}.txt  |  {preview}...")
                    txt_idx += 1

print(f"\nTotal: {fig_idx} figures, {txt_idx} tables extracted")
