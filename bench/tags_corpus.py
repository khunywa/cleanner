"""Verification de la detection des tags sur toutes les pages disponibles (lecture seule).
  python bench/tags_corpus.py sauver <fichier.npz>     -> enregistre masques et nombres de tags
  python bench/tags_corpus.py comparer <fichier.npz>   -> recalcule avec le code actuel et compare
"""
import glob, os, sys, time
import numpy as np
from PIL import Image
ICI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(ICI))
import moteur as M

SCAN = os.environ.get("CLEAN_SCAN", os.path.expanduser("~/Desktop/scan/serie"))
pages = sorted(glob.glob(SCAN + "/indomitable/*/*.jpg") + glob.glob(SCAN + "/ranker/*/*.jpg"))
pages += sorted(glob.glob(os.path.join(ICI, "data", "*.psd")))


def charge(p):
    return M.load(p)[0] if p.endswith(".psd") else np.array(Image.open(p).convert("RGB"))


mode, fichier = sys.argv[1], sys.argv[2]
ref = dict(np.load(fichier)) if mode == "comparer" else {}
out, total, n_tags, diff = {}, 0.0, 0, 0
for p in pages:
    b = charge(p)
    t = time.perf_counter(); m, n = M.detect_tags(b); total += time.perf_counter() - t
    k = os.path.relpath(p, SCAN if p.startswith(SCAN) else ICI).replace("\\", "/")
    n_tags += n
    boites = np.array([[s[0].start, s[0].stop, s[1].start, s[1].stop] for s in M.ndimage.find_objects(M.ndimage.label(m)[0])], np.int32).reshape(-1, 4)
    out[k] = boites
    if mode == "comparer":
        if k not in ref or not np.array_equal(ref[k], boites):
            diff += 1; print("DIFFERENCE", k, "avant", ref.get(k), "apres", boites)
print(f"{len(pages)} pages, {n_tags} tags, temps total detect_tags {total:.1f}s ({total / len(pages):.3f}s/page)")
if mode == "sauver":
    np.savez(fichier, **out)
else:
    print("pages differentes :", diff)
