"""
Combiner Script: Assembles all 8 parts into a single Jupyter Notebook (.ipynb)
mlpaneldata -- Full Tutorial Notebook
Author: Dr Merwan Roudane
"""

import json
import sys
import importlib.util
import os

# Fix Windows console encoding
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def load_cells_from_file(filepath):
    """Load cells list from a Python part file."""
    spec = importlib.util.spec_from_file_location("part", filepath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cells


def create_notebook(cells, output_path):
    """Create a Jupyter Notebook from a list of cells."""
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
                "mimetype": "text/x-python",
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "pygments_lexer": "ipython3",
                "file_extension": ".py",
                "nbconvert_exporter": "python"
            }
        },
        "cells": []
    }

    for i, cell in enumerate(cells):
        formatted_cell = {
            "cell_type": cell.get("cell_type", "code"),
            "metadata": cell.get("metadata", {}),
            "source": cell.get("source", []),
        }
        formatted_cell["id"] = f"cell_{i:04d}"

        if formatted_cell["cell_type"] == "code":
            formatted_cell["outputs"] = []
            formatted_cell["execution_count"] = None

        notebook["cells"].append(formatted_cell)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, ensure_ascii=False, indent=1)

    return len(notebook["cells"])


def main():
    parts_dir = os.path.dirname(os.path.abspath(__file__))

    # Part files in order
    part_files = [
        "part01_title_setup.py",
        "part02_data_exploration.py",
        "part03_pretests.py",
        "part04_linear_models.py",
        "part05_tables_posttests.py",
        "part06_dnn_panel.py",
        "part06b_filters_deep.py",
        "part07_inn_pcf.py",
        "part08_hybrid_comparison.py",
    ]

    all_cells = []

    print("=" * 65)
    print("📓 mlpaneldata — Jupyter Notebook Builder")
    print("   Author: Dr Merwan Roudane")
    print("=" * 65)

    for part_file in part_files:
        filepath = os.path.join(parts_dir, part_file)
        if not os.path.exists(filepath):
            print(f"  ❌ NOT FOUND: {part_file}")
            continue

        cells = load_cells_from_file(filepath)
        all_cells.extend(cells)
        print(f"  ✅ Loaded {len(cells):>3} cells from {part_file}")

    print(f"\n{'─' * 65}")
    print(f"  📊 Total cells: {len(all_cells)}")

    md_cells = sum(1 for c in all_cells if c.get('cell_type') == 'markdown')
    code_cells = sum(1 for c in all_cells if c.get('cell_type') == 'code')
    print(f"  📝 Markdown cells: {md_cells}")
    print(f"  💻 Code cells: {code_cells}")

    # Output path (parent directory)
    output_dir = os.path.dirname(parts_dir)
    output_path = os.path.join(
        output_dir,
        "mlpaneldata_complete_tutorial.ipynb"
    )

    total = create_notebook(all_cells, output_path)

    file_size = os.path.getsize(output_path)
    print(f"\n{'═' * 65}")
    print(f"  🎉 SUCCESS! Notebook created!")
    print(f"  📄 File: {output_path}")
    print(f"  📦 Size: {file_size / 1024:.1f} KB")
    print(f"  📊 Cells: {total}")
    print(f"  📝 Markdown: {md_cells}")
    print(f"  💻 Code: {code_cells}")
    print(f"{'═' * 65}")


if __name__ == "__main__":
    main()
