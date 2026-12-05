"""src/kaggle_nb_honest_stack.py (# %% hücreli) -> kaggle_upload/notebook/*.ipynb"""
import json, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "src", os.environ.get("NB_SRC", "kaggle_nb_honest_stack.py")), encoding="utf-8").read()
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    is_md = block.startswith(" [markdown]")
    body = block.split("\n", 1)[1].strip("\n")
    if is_md:
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append({"cell_type": "markdown", "metadata": {}, "source": body.splitlines(keepends=True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.splitlines(keepends=True)})
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.environ.get("NB_OUT", os.path.join(ROOT, "kaggle_upload", "notebook", "s6e11-honest-stack.ipynb"))
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Yazıldı:", out, "| hücre:", len(cells))
