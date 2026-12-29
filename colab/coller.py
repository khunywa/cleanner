"""Colle et redecoupe avec SmartStitch les chapitres (un zip par chapitre) d'un Google Drive : coller_drive.ipynb.

Chaque dossier « Serie » donne un dossier « Serie - SmartStitch » a cote. Les originaux ne sont jamais modifies, et une
relance reprend la ou on s'est arrete."""
import collections, os, re, shutil, subprocess, sys, tempfile, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image

SUFFIXE = " - SmartStitch"
DEJA = (SUFFIXE.lower(), " - switch")            # dossiers deja colles, y compris a la main
IMAGES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
Image.MAX_IMAGE_PIXELS = None


def _cle(nom):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", nom)]


def series(racine, filtre=""):
    """Les dossiers de `racine` qui contiennent des zips, sauf ceux deja colles."""
    r = []
    for d in sorted(os.listdir(racine)):
        p = os.path.join(racine, d)
        if os.path.isdir(p) and not d.startswith(".") and not d.lower().rstrip().endswith(DEJA) and filtre.strip().lower() in d.lower():
            z = sorted((f for f in os.listdir(p) if f.lower().endswith(".zip")), key=_cle)
            if z:
                r.append((p, z))
    return r


def compter(racine):
    """Nombre d'images dans les zips de chaque dossier (lit seulement la liste des fichiers, pas les images)."""
    total = 0
    for d in sorted(os.listdir(racine)):
        p = os.path.join(racine, d)
        zs = [f for f in os.listdir(p) if f.lower().endswith(".zip")] if os.path.isdir(p) else []
        if not zs:
            continue
        n = 0
        for f in zs:
            try:
                with zipfile.ZipFile(os.path.join(p, f)) as z:
                    n += sum(x.lower().endswith(IMAGES + (".psd",)) and "__MACOSX" not in x for x in z.namelist())
            except (zipfile.BadZipFile, OSError):
                print(f"  {f} : illisible")
        colle = d.lower().rstrip().endswith(DEJA)
        total += n if colle else 0
        print(f"{d} : {len(zs)} chapitres, {n} images", flush=True)
    print(f"\nTotal des dossiers collés : {total} images")
    return total


def _images(dossier):
    r = []
    for f in sorted(os.listdir(dossier), key=_cle):
        with Image.open(os.path.join(dossier, f)) as im:
            im.load()                           # une page abimee arrete le chapitre au lieu de laisser un trou
            r.append(im.size)
    return r


def coller(zip_in, zip_out, smartstitch, hauteur=5000, sortie=".png"):
    """Un chapitre. Renvoie (pages avant, pages apres)."""
    with tempfile.TemporaryDirectory() as t:
        ch = os.path.join(t, "ch"); os.mkdir(ch)
        with zipfile.ZipFile(zip_in) as z:
            noms = sorted((n for n in z.namelist() if n.lower().endswith(IMAGES) and "__MACOSX" not in n
                           and not os.path.basename(n).startswith(".")), key=_cle)
            if not noms:
                raise RuntimeError("aucune image dans le zip")
            for i, n in enumerate(noms):
                with z.open(n) as a, open(os.path.join(ch, f"{i:05d}{os.path.splitext(n)[1].lower()}"), "wb") as b:
                    shutil.copyfileobj(a, b)
        avant = _images(ch)
        largeurs = collections.Counter()
        for w, h in avant:
            largeurs[w] += h
        w = largeurs.most_common(1)[0][0]
        cmd = [sys.executable, "SmartStitchConsole.py", "-i", ch, "-sh", str(hauteur), "-t", sortie, "-lq", "100"]
        if len(largeurs) > 1:                   # sinon SmartStitch laisse une bande noire a cote des pages etroites
            cmd += ["-cw", str(w)]
        r = subprocess.run(cmd, cwd=smartstitch, capture_output=True, text=True)
        out = ch + " [stitched]"
        if r.returncode or not os.path.isdir(out):
            raise RuntimeError("SmartStitch : " + ((r.stderr or r.stdout).strip().splitlines() or ["erreur"])[-1][:200])
        apres = _images(out)
        attendu = sum(h if a == w else int(h / a * w) for a, h in avant)
        if not 0 <= attendu - sum(h for _, h in apres) <= 2:    # SmartStitch laisse la derniere ligne du chapitre
            raise RuntimeError(f"hauteur inattendue ({sum(h for _, h in apres)} au lieu de {attendu})")
        local = os.path.join(t, "r.zip")
        n = max(3, len(str(len(apres))))
        with zipfile.ZipFile(local, "w") as z:
            for i, f in enumerate(sorted(os.listdir(out), key=_cle)):
                z.write(os.path.join(out, f), f"{i + 1:0{n}d}{sortie}")
        tmp = zip_out + ".part"
        try:
            shutil.copyfile(local, tmp); os.replace(tmp, zip_out)
        except OSError:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
    return len(avant), len(apres)


def tout(racine, smartstitch, filtre="", hauteur=5000, sortie=".png", maxi=0):
    """`maxi` chapitres par serie (0 : tous). Un chapitre en echec n'arrete pas les autres."""
    choix = series(racine, filtre)
    if not choix:
        print("Aucun dossier avec des zips trouvé à la racine de ton Drive."); return
    travaux = []
    for p, zs in choix:
        dest = p + SUFFIXE; os.makedirs(dest, exist_ok=True)
        reste = [z for z in (zs[:maxi] if maxi else zs) if not os.path.exists(os.path.join(dest, z))]
        print(f"{os.path.basename(p)} : {len(zs)} chapitres, {len(reste)} à coller")
        travaux += [(os.path.join(p, z), os.path.join(dest, z)) for z in reste]
    t0, rate = time.time(), []
    with ThreadPoolExecutor(2) as ex:
        f = {ex.submit(coller, a, b, smartstitch, hauteur, sortie): a for a, b in travaux}
        for k, x in enumerate(as_completed(f), 1):
            nom = os.path.basename(os.path.dirname(f[x]))[:28] + " / " + os.path.basename(f[x])
            try:
                a, b = x.result(); m = f"{a} pages -> {b}"
            except Exception as e:
                rate.append(nom); m = f"ÉCHEC ({str(e)[:200]})"
                if getattr(e, "errno", None) in (28, 122):
                    ex.shutdown(wait=False, cancel_futures=True); print("Ton Drive est plein : fais de la place puis relance."); break
            reste = (time.time() - t0) / k * (len(f) - k) / 60
            print(f"[{k}/{len(f)}] {nom} : {m}  (reste ≈ {reste:.0f} min)", flush=True)
    print(f"\nTerminé en {(time.time() - t0) / 60:.0f} min, {len(rate)} échec(s)." + (" Relance la case pour les réessayer." if rate else ""))
    return rate
