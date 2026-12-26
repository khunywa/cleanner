"""Nettoyage de texte en ligne de commande (la meme chose que l'app web, sans interface).

  1. Dans Photoshop, cree un calque nomme "masque" et peins par-dessus chaque texte a effacer.
  2. nettoyer.bat page01.psd page02.psd [--qualite rapide|normal|max] [--prompt "..."]
     -> planches de comparaison dans "variantes/", variante 1 ecrite dans le calque "Clean - ..." (sinon "Clean texte").
  3. nettoyer.bat page01.psd --appliquer 3   (applique une autre variante)
  --auto : detecte tout le texte tout seul (pas besoin de calque "masque").
  --decor-auto : sans --prompt, decrit le decor de chaque zone automatiquement (tagger d'anime, sur le CPU).
  Le texte dans une bulle unie est rempli directement de la couleur de la bulle, sans IA.

Options : --variantes N et --steps N remplacent les valeurs du niveau de qualite.
"""
import argparse, os, time
import numpy as np
from PIL import Image, ImageDraw
import moteur as M


def run(path, args):
    t0 = time.time()
    base, mask = M.load(path)
    name = os.path.splitext(os.path.basename(path))[0]
    if args.auto:
        txt, tg = M.detect_text(base, sfx=args.sfx, coreen=args.coreen), M.detect_tags(base)[0]
        det = np.maximum.reduce([txt, tg, M.tags_par_couleur(base, txt, deja=tg)[0]])
        mask = det if mask is None else np.maximum(mask, det)
    if mask is None or not mask.any():
        print(f"[{name}] pas de calque 'masque' (ou rien detecte avec --auto) -> ignore"); return
    mask, bulles = M.split_bubbles(base, mask)
    seeds = [args.appliquer] if args.appliquer else list(range(1, args.variantes + 1))
    apply_seed = args.appliquer or 1
    vdir = os.path.join(os.path.dirname(os.path.abspath(path)), "variantes"); os.makedirs(vdir, exist_ok=True)
    patches = [(bulles["x"], bulles["y"], bulles["rgb"], bulles["alpha"])] if bulles else []
    zs = M.zones(mask)
    for zi, z in enumerate(zs, 1):
        prompt, prep = args.prompt, None
        if args.decor_auto and not args.prompt.strip():
            prep = M.prepare_zone(base, z)
            prompt, decor = M.legende_zone(prep[3], prep[1])
            print(f"[{name}] zone {zi} : decor {decor or '(rien de reconnu)'}")
        crop, alpha, res = M.generate_zone(base, z, seeds, args.qualite, prompt, prep=prep)
        patches.append((z[0], z[1], res[apply_seed], alpha))
        if not args.appliquer:
            tiles = [("original", crop)] + [(f"variante {s}", M.apercu(res[s], crop, alpha)) for s in seeds]
            cols = min(len(tiles), 3); rows = (len(tiles) + cols - 1) // cols; ts = min(z[2], 600)
            sheet = Image.new("RGB", (cols * ts, rows * (ts + 34)), "white"); d = ImageDraw.Draw(sheet)
            for k, (lab, t) in enumerate(tiles):
                c, r = k % cols, k // cols
                sheet.paste(Image.fromarray(t).resize((ts, ts)), (c * ts, r * (ts + 34) + 34))
                d.text((c * ts + 8, r * (ts + 34) + 6), lab, fill="black", font_size=22)
            sheet.save(os.path.join(vdir, f"{name}_zone{zi}.png"))
    M.apply_patches(path, patches)
    print(f"[{name}] variante {apply_seed} appliquee, {len(zs)} zone(s) IA, "
          f"{bulles['count'] if bulles else 0} bulle(s), {time.time() - t0:.0f} s -> {vdir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("psd", nargs="+")
    ap.add_argument("--qualite", choices=list(M.QUALITES), default="normal")
    ap.add_argument("--variantes", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--appliquer", type=int, default=0)
    ap.add_argument("--auto", action="store_true", help="detecte automatiquement le texte et les tags de sites")
    ap.add_argument("--sfx", action="store_true", help="avec --auto : efface aussi les SFX")
    ap.add_argument("--coreen", action="store_true",
                    help="avec --auto : efface aussi les dialogues coreens (japonais, chinois)")
    ap.add_argument("--decor-auto", action="store_true", help="sans --prompt : decrit le decor de chaque zone")
    args = ap.parse_args()
    q = M.QUALITES[args.qualite]
    args.variantes = args.variantes or q["variantes"]
    if args.steps:
        q["steps"] = args.steps
    print(f"qualite {args.qualite} : {q['steps']} etapes, {args.variantes} variantes"
          f"{', passe de finition' if q['finition'] else ''}")
    for p in args.psd:
        run(p, args)
