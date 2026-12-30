"""Essai des IA de dessin sur Google Colab (essai_ias.ipynb) : memes etapes que l'app, sans l'interface.

  preparer()            modele de detection
  zones = analyser(p)   texte detecte, bulles unies remplies sans IA, decor pre-rempli pour chaque zone de dessin
  comparer(zones, ...)  chaque IA sur chaque zone ; une planche par zone, plus tous les resultats dans un zip"""
import gc, hashlib, os, sys, time, urllib.request, zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
import moteur as M                      # noqa: E402
from moteur import generation, ias, modeles   # noqa: E402

DETECTEUR = "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx"
SHA = "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f"
SORTIE = os.path.join(RACINE, "resultats")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def preparer():
    if not os.path.exists(M.DETECTOR) or _sha(M.DETECTOR) != SHA:
        os.makedirs(os.path.dirname(M.DETECTOR), exist_ok=True)
        urllib.request.urlretrieve(DETECTEUR, M.DETECTOR + ".part")
        if _sha(M.DETECTOR + ".part") != SHA:
            raise RuntimeError("Le modèle de détection est mal téléchargé : relance cette case.")
        os.replace(M.DETECTOR + ".part", M.DETECTOR)
    if M.torch.cuda.is_available():
        c = M.torch.cuda.get_device_properties(0)
        print(f"Prêt. Carte graphique : {c.name}, {c.total_memory / 2**30:.0f} Go")
    else:
        print("ATTENTION : pas de carte graphique. Menu Exécution > Modifier le type d'exécution > GPU T4, puis recommence.")


def ouvrir(chemin):
    if chemin.lower().endswith(".psd"):
        return M.load(chemin)
    im = ImageOps.exif_transpose(Image.open(chemin)).convert("RGB")
    return np.array(im), None


def analyser(chemins, maxi=3, sfx=True, coreen=True):
    """Les zones de dessin a refaire, au plus `maxi`, en alternant les pages. Un calque "masque" d'un PSD passe avant
    la detection."""
    pages = []
    for c in chemins:
        nom = os.path.basename(c)
        try:
            base, mask = ouvrir(c)
        except Exception as e:
            print(f"{nom} : image illisible ({e})"); continue
        if mask is None or not mask.any():
            mask = M.detect_text(base, sfx=sfx, coreen=coreen)
            mask = np.maximum(mask, M.detect_tags(base)[0])
        if not mask.any():
            print(f"{nom} : aucun texte trouvé"); continue
        art, bulles = M.split_bubbles(base, mask)
        zs = sorted(M.zones(art), key=lambda z: -int((z[3] > 0).sum()))
        print(f"{nom} : {bulles['count'] if bulles else 0} bulle(s) remplie(s) sans IA, {len(zs)} zone(s) de dessin")
        pages.append([(nom, base, z) for z in zs])
    choix = []
    while len(choix) < maxi and any(pages):
        for p in pages:
            if p and len(choix) < maxi:
                choix.append(p.pop(0))
    if not choix:
        print("Aucun texte posé sur un dessin : essaie une page avec un bruitage sur le décor.")
    return [(nom, base, z, M.prepare_zone(base, z)) for nom, base, z in choix]


def telecharger(ia):
    f = ias.fiche(ia)
    if ias.dossier(ia) is None:
        from huggingface_hub import snapshot_download
        print(f"Téléchargement de {f['nom']} (≈ {f['go']} Go)…", flush=True)
        snapshot_download(f["repo"], allow_patterns=list(f["fichiers"]))
        if ias.dossier(ia) is None:
            raise RuntimeError("téléchargement incomplet, relance cette case")


def _planche(cases, chemin, cote=512):
    try:
        police = ImageFont.truetype("DejaVuSans.ttf", 24)      # celle de Pillow n'a pas les accents
    except OSError:
        police = ImageFont.load_default()
    n = min(3, len(cases)); r = (len(cases) + n - 1) // n
    im = Image.new("RGB", (n * cote, r * (cote + 36)), "white"); d = ImageDraw.Draw(im)
    for k, (titre, x) in enumerate(cases):
        px, py = k % n * cote, k // n * (cote + 36)
        im.paste(Image.fromarray(x).resize((cote - 6, cote - 6), Image.LANCZOS), (px + 3, py + 36))
        d.text((px + 8, py + 4), titre, fill="black", font=police)
    im.save(chemin, quality=92)
    return im


def comparer(zones, choix, versions=2, qualite="normal", montrer=None):
    """choix : noms d'IA du catalogue. Une IA qui echoue n'arrete pas les autres. Renvoie le chemin du zip."""
    cuda = M.torch.cuda.is_available()
    os.makedirs(SORTIE, exist_ok=True)
    for f in os.listdir(SORTIE):
        os.remove(os.path.join(SORTIE, f))
    cases = [[("Avant", prep[0])] for _, _, _, prep in zones]
    mesures = []
    for ia in choix:
        nom = ias.fiche(ia)["nom"]
        try:
            telecharger(ia)
            if cuda:
                M.torch.cuda.reset_peak_memory_stats()
            t0, temps = time.time(), []
            for i, (page, base, z, prep) in enumerate(zones):
                t = time.time()
                crop, alpha, res = M.generate_zone(base, z, list(range(1, versions + 1)), qualite, "", prep=prep, ia=ia)
                temps.append(time.time() - t)
                for s, sd in res.items():
                    x = M.apercu(sd, crop, alpha)
                    Image.fromarray(x).save(os.path.join(SORTIE, f"zone{i + 1}_{ia}_{s}.png"))
                    cases[i].append((f"{nom} - {s}", x))
                print(f"{nom} : zone {i + 1}/{len(zones)} en {temps[-1]:.0f} s", flush=True)
            # la 1re zone compte aussi le chargement de l'IA
            suite = temps[1:] or temps
            mesures.append(f"{nom} : {sum(suite) / len(suite) / versions:.0f} s par version, {time.time() - t0:.0f} s en tout"
                           + (f", {M.torch.cuda.max_memory_allocated() / 2**30:.1f} Go de mémoire vidéo au plus" if cuda else ""))
        except Exception as e:
            mesures.append(f"{nom} : ÉCHEC ({type(e).__name__} : {str(e)[:200]})"); print(mesures[-1], flush=True)
        with modeles.GPU_LOCK:
            modeles.oublier_ia(ia)
        gc.collect()
    for i, c in enumerate(cases):
        im = _planche(c, os.path.join(SORTIE, f"planche_zone{i + 1}.jpg"))
        if montrer:
            print(f"\nZone {i + 1} ({zones[i][0]})"); montrer(im)
    print("\n" + "\n".join(mesures))
    with open(os.path.join(SORTIE, "mesures.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(mesures) + "\n")
    z = os.path.join(RACINE, "resultats.zip")
    with zipfile.ZipFile(z, "w") as a:
        for f in sorted(os.listdir(SORTIE)):
            a.write(os.path.join(SORTIE, f), f)
    return z
