"""src/colab5_gpt2_anywhere.py (# %% hücreli) -> colab_notebooks/s6e11_colab_5_gpt2_anywhere.ipynb"""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "src", "colab5_gpt2_anywhere.py"), encoding="utf-8").read()
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    is_md = block.startswith(" [markdown]")
    body = block.split("\n", 1)[1].strip("\n")
    if is_md:
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append({"cell_type": "markdown", "metadata": {}, "source": body.splitlines(keepends=True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": body.splitlines(keepends=True)})
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(ROOT, "colab_notebooks", "s6e11_colab_5_gpt2_anywhere.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Yazıldı:", out, "| hücre:", len(cells))
