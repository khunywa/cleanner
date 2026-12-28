"""Description automatique du decor d'une zone, pour le prompt de SDXL quand le champ "Decor" est vide.

Un tagger d'images d'anime (WD EVA02-Large Tagger v3, ONNX, ~1,2 Go) donne des mots-cles sur la zone deja
pre-remplie par LaMa, donc sans le texte : "sky, cloud, energy beam, emphasis lines"... Ces mots decrivent le
decor bien mieux qu'un modele de legende generaliste (essai avec Florence-2 : il voit un personnage presque
partout dans les webtoons). Les mots-cles de personnes (cheveux, yeux, "1girl"...) et le meta (case de BD,
texte, interface de jeu) sont retires : SDXL ne doit pas dessiner de personnage dans la zone.
Sur le CPU (~1 s par zone), dans le fil qui prepare les zones pendant que le GPU genere la precedente."""
import csv, os, re, threading
import numpy as np
from PIL import Image
from profil import etape

LEGENDE_ID = os.environ.get("CLEAN_TAGGER", "SmilingWolf/wd-eva02-large-tagger-v3")
STYLE = "manhwa webtoon panel, sharp clean lineart, cel shading, high quality"
SEUIL = 0.30
MOTS_MAX = 14                 # CLIP de SDXL lit 77 jetons : la fin du prompt garde le style
_session = _tags = None
_lock = threading.Lock()

# personnes, corps, vetements, expressions, cadrages de portrait
PERSONNES = re.compile(
    r"(^|_)(\d\+?(girl|boy|other)s?|girls?|boys?|male|female|solo|multiple|people|person|humans?|"
    r"hair\w*|bangs|ahoge|ponytail|braid|eyes?|eyelashes|pupils|iris|skin|mouth|teeth|fang|lips|tongue|face|"
    r"nose|ears?|neck|collarbone|shoulders?|chest|breasts?|hands?|arms?|fingers?|nails|legs?|feet|"
    r"shirt|dress|jacket|coat|hoodie|uniform|clothes|clothing|tie|necktie|collar|sleeves?|gloves?|hat|"
    r"smile|blush|frown|tears|crying|angry|expression|looking|open|closed|parted|teeth|"
    r"portrait|upper|lower|body|close-up|profile|from|holding|persona|focus|reflection|virtual|youtuber)(_|$)")
# meta : mise en page de BD, texte, interface, signature...
META = re.compile(r"(^|_)(no_humans|comic|koma|\dkoma|silent|text|speech|bubble|sound_effects|onomatopoeia|meme|"
                  r"gameplay|mechanics|health_bar|heads-up|display|logo|watermark|signature|artist|"
                  r"translat\w*|commentary|border|letterboxed|parody|official|cover|page|panel)(_|$)|^[!?]+$")


def _charger():
    global _session, _tags
    if _session is None:
        with etape("chargement_modeles"):
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            modele = hf_hub_download(LEGENDE_ID, "model.onnx")
            with open(hf_hub_download(LEGENDE_ID, "selected_tags.csv"), encoding="utf-8") as f:
                _tags = [(r["name"], r["category"]) for r in csv.DictReader(f)]
            _session = ort.InferenceSession(modele, providers=["CPUExecutionProvider"])
    return _session, _tags


def charge():
    return _session is not None


def decharger():
    """Rend la memoire du tagger (~1,2 Go) ; il se recharge a la demande."""
    global _session, _tags
    with _lock:
        _session = _tags = None


def fenetre(pre, cm, marge=0.6, mini=256):
    """Partie de la zone autour du texte efface : sa boite, agrandie de `marge` de chaque cote (au moins
    `mini` px de cote). Le reste du carre (souvent un personnage voisin) n'est pas decrit."""
    ys, xs = np.nonzero(cm)
    side = pre.shape[0]
    if not len(ys):
        return pre
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    h = max(int((y1 - y0) * (1 + 2 * marge)), mini); w = max(int((x1 - x0) * (1 + 2 * marge)), mini)
    h, w = min(h, side), min(w, side)
    ya, xa = int(np.clip(cy - h // 2, 0, side - h)), int(np.clip(cx - w // 2, 0, side - w))
    return pre[ya:ya + h, xa:xa + w]


def mots_cles(img, seuil=SEUIL):
    """Mots-cles generaux (categorie 0 du tagger) d'une image numpy RGB : [(nom, score)], du plus sur au moins sur."""
    with _lock:
        session, tags = _charger()
        with etape("legende"):
            entree = session.get_inputs()[0]; taille = entree.shape[1]
            h, w = img.shape[:2]; m = max(h, w)
            carre = Image.new("RGB", (m, m), (255, 255, 255))      # le tagger attend un carre, fond blanc
            carre.paste(Image.fromarray(img), ((m - w) // 2, (m - h) // 2))
            x = np.asarray(carre.resize((taille, taille), Image.BICUBIC), np.float32)[..., ::-1][None]  # BGR, 0-255
            p = session.run(None, {entree.name: np.ascontiguousarray(x)})[0][0]
    return sorted(((tags[i][0], float(p[i])) for i in np.nonzero(p >= seuil)[0] if tags[i][1] == "0"),
                  key=lambda t: -t[1])


def filtrer(tags):
    """Mots-cles du decor seulement (ni personnes, ni meta), au plus MOTS_MAX, en mots separes par des espaces."""
    out = []
    for nom, _ in tags:
        if PERSONNES.search(nom) or META.search(nom):
            continue
        mot = nom.replace("_", " ")
        if mot not in out:
            out.append(mot)
    return out[:MOTS_MAX]


def legende_zone(pre, cm):
    """Prompt SDXL pour une zone : mots-cles du decor autour du texte (deja efface par LaMa) + style.
    Renvoie (prompt, description) ; description vide si rien d'utile n'a ete reconnu (le prompt est alors le
    prompt par defaut)."""
    img = fenetre(pre, cm)
    desc = ", ".join(filtrer(mots_cles(img))) if min(img.shape[:2]) >= 32 else ""
    return (f"{desc}, {STYLE}" if desc else f"detailed background, {STYLE}"), desc
