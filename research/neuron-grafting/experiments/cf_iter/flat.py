"""The h-scripts were written to run from one flat folder. This rebuilds that
view as symlinks in _flat/ (git-ignored): python flat.py && cd _flat && python h113_update.py"""
import os
here = os.path.dirname(os.path.abspath(__file__))
flat = os.path.join(here, "_flat")
os.makedirs(flat, exist_ok=True)
for d in sorted(os.listdir(here)):
    src = os.path.join(here, d)
    if d == "_flat": continue
    # link the folder too: a script may open a data folder as HERE/<name>
    items = [(d, src)] + ([(f, os.path.join(src, f)) for f in os.listdir(src)] if os.path.isdir(src) else [])
    for name, target in items:
        link = os.path.join(flat, name)
        if not os.path.lexists(link): os.symlink(target, link)
assert os.path.exists(os.path.join(flat, "evalkit.py")), "flat view is missing the shared evalkit module"
print(len(os.listdir(flat)), "links in", flat)
