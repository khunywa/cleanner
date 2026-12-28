"""Tests (sans GPU ni telechargement de modele) de la description automatique du decor, des generations rangees
sur disque et de la file d'attente."""
import base64, io, os, sys, time
import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moteur as M  # noqa: E402
import file_attente as FA  # noqa: E402
from psd_tools import PSDImage                    # noqa: E402
from psd_tools.api.layers import PixelLayer       # noqa: E402


@pytest.fixture(autouse=True)
def sans_notification(monkeypatch):
    monkeypatch.setenv("CLEAN_NOTIF", "0")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import app
    monkeypatch.setattr(app, "ATTENTE_DIR", str(tmp_path / "attente"))
    monkeypatch.setattr(app, "_FILE", None)
    return TestClient(app.app)


def _png(w, h, box):
    a = Image.new("RGBA", (w, h), (0, 0, 0, 0)); ImageDraw.Draw(a).rectangle(box, fill=(255, 0, 0, 255))
    b = io.BytesIO(); a.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def _psd_bulle(path):
    psd = PSDImage.new("RGB", (400, 600))
    img = Image.new("RGBA", (400, 600), (255, 255, 255, 255))
    ImageDraw.Draw(img).rectangle([100, 200, 300, 230], fill=(10, 10, 10, 255))
    psd.append(PixelLayer.frompil(img, psd, "Origine", 0, 0)); psd.save(path)
    return path


def _psd_dessin(path):
    """Texte pose sur un dessin (bruit) : va a SDXL, pas au remplissage uni."""
    rng = np.random.default_rng(3)
    img = np.full((1200, 800, 4), 255, np.uint8)
    img[300:1000, :, :3] = rng.integers(0, 256, (700, 800, 3), dtype=np.uint8)
    img[600:630, 200:600, :3] = 10
    psd = PSDImage.new("RGB", (800, 1200))
    psd.append(PixelLayer.frompil(Image.fromarray(img, "RGBA"), psd, "Origine", 0, 0)); psd.save(path)
    return path


def _composite(p):
    return np.array(PSDImage.open(p).composite(force=True).convert("RGB"))


# ---------------- description du decor ----------------
def test_filtre_ne_garde_que_le_decor():
    tags = [("comic", .94), ("sky", .93), ("green_hair", .9), ("1girl", .84), ("emphasis_lines", .84),
            ("energy_beam", .81), ("very_long_hair", .77), ("cloud", .72), ("solo", .53), ("2koma", .41),
            ("korean_text", .99), ("no_humans", .95), ("purple_eyes", .85), ("black_shirt", .44),
            ("close-up", .8), ("health_bar", .9), ("!?", .43), ("blue_sky", .43), ("sky", .3)]
    assert M.legende.filtrer(tags) == ["sky", "emphasis lines", "energy beam", "cloud", "blue sky"]


def test_fenetre_autour_du_texte():
    pre = np.zeros((1024, 1024, 3), np.uint8)
    cm = np.zeros((1024, 1024), np.uint8); cm[500:520, 400:600] = 255
    f = M.legende.fenetre(pre, cm)
    assert f.shape[:2] == (256, 440)                                    # boite agrandie, au moins 256 px
    cm[:] = 0; cm[0:10, 1000:1024] = 255
    assert M.legende.fenetre(pre, cm).shape[:2] == (256, 256)          # collee au bord : reste dans le carre


def test_legende_zone_prompt(monkeypatch):
    pre = np.zeros((512, 512, 3), np.uint8); cm = np.zeros((512, 512), np.uint8); cm[200:220, 100:300] = 255
    monkeypatch.setattr(M.legende, "mots_cles", lambda img, seuil=0.3: [("sky", .9), ("1boy", .9), ("cloud", .5)])
    prompt, desc = M.legende_zone(pre, cm)
    assert desc == "sky, cloud" and prompt.startswith("sky, cloud, manhwa webtoon panel")
    monkeypatch.setattr(M.legende, "mots_cles", lambda img, seuil=0.3: [("1girl", .9)])
    prompt, desc = M.legende_zone(pre, cm)
    assert desc == "" and prompt.startswith("detailed background")


def _faux_modeles(monkeypatch, prompts):
    """SDXL, LaMa et le tagger remplaces par des fonctions instantanees ; les prompts recus sont notes."""
    import app
    monkeypatch.setattr(app.M, "pipe", lambda ia: None); monkeypatch.setattr(app.M, "lama", lambda: None)

    def prep(base, z, zi=None):
        x0, y0, s, cm = z
        crop = base[y0:y0 + s, x0:x0 + s].copy()
        return crop, cm, (cm > 0).astype(np.float32), crop

    def gen(base, z, seeds, qualite, prompt, on_step=None, prep=None, zi=None, ia="sdxl"):
        prompts.append(prompt)
        crop, _, alpha, _ = prep
        for _ in range(len(seeds) * M.steps_per_variant(qualite)):
            on_step()
        return crop, alpha, {s: np.full_like(crop, 40 * s) for s in seeds}
    monkeypatch.setattr(app.M, "prepare_zone", prep)
    monkeypatch.setattr(app.M, "generate_zone", gen)
    monkeypatch.setattr(app.M, "legende_zone", lambda pre, cm: ("sky, cloud, STYLE", "sky, cloud"))


def _attendre(client, jid):
    for _ in range(400):
        j = client.get(f"/api/job/{jid}").json()
        if j["state"] != "en cours":
            return j
        time.sleep(0.05)
    raise AssertionError("generation bloquee")


def test_generation_avec_decor_automatique(client, tmp_path, monkeypatch):
    prompts = []
    _faux_modeles(monkeypatch, prompts)
    p = _psd_dessin(str(tmp_path / "d.psd"))
    mk = _png(800, 1200, [195, 595, 605, 635])
    jid = client.post("/api/generate", json={"path": p, "mask": mk, "qualite": "rapide", "prompt_auto": True}).json()["job"]
    j = _attendre(client, jid)
    assert j["state"] == "fini" and j["zones"] and j["zones"][0]["decor"] == "sky, cloud"
    assert prompts == ["sky, cloud, STYLE"] * len(j["zones"])
    # un decor ecrit a la main l'emporte ; sans la case, rien n'est decrit
    jid = client.post("/api/generate", json={"path": p, "mask": mk, "qualite": "rapide", "prompt_auto": True,
                                             "prompt": "red sky"}).json()["job"]
    assert _attendre(client, jid)["zones"][0]["decor"] is None and prompts[-1] == "red sky"
    jid = client.post("/api/generate", json={"path": p, "mask": mk, "qualite": "rapide"}).json()["job"]
    assert _attendre(client, jid)["zones"][0]["decor"] is None and prompts[-1] == ""


def test_decor_indisponible_garde_le_prompt_par_defaut(client, tmp_path, monkeypatch):
    prompts = []
    _faux_modeles(monkeypatch, prompts)
    import app

    def panne(pre, cm):
        raise OSError("hors ligne")
    monkeypatch.setattr(app.M, "legende_zone", panne)
    p = _psd_dessin(str(tmp_path / "d.psd"))
    jid = client.post("/api/generate", json={"path": p, "mask": _png(800, 1200, [195, 595, 605, 635]),
                                             "qualite": "rapide", "prompt_auto": True}).json()["job"]
    j = _attendre(client, jid)
    assert j["state"] == "fini" and "hors ligne" in j["avert"] and prompts[-1] == ""


# ---------------- generations rangees sur disque ----------------
def test_generation_rangee_sur_disque_identique(client, tmp_path, monkeypatch):
    import app
    _faux_modeles(monkeypatch, [])
    p1, p2 = _psd_dessin(str(tmp_path / "a.psd")), _psd_dessin(str(tmp_path / "b.psd"))
    mk = _png(800, 1200, [195, 595, 605, 635])
    j1 = client.post("/api/generate", json={"path": p1, "mask": mk, "qualite": "rapide"}).json()["job"]
    j2 = client.post("/api/generate", json={"path": p2, "mask": mk, "qualite": "rapide"}).json()["job"]
    _attendre(client, j1); _attendre(client, j2)
    dossier = str(tmp_path / "rangee")
    app.stocker_job(j2, dossier)
    assert all("fichier" in z and "res" not in z for z in app.JOBS[j2]["data"])
    for s in (0, 1, 2):
        a = client.get(f"/api/job/{j1}/0/{s}.jpg"); b = client.get(f"/api/job/{j2}/0/{s}.jpg")
        assert a.status_code == b.status_code == 200 and a.content == b.content
    # apres un redemarrage : la generation est relue depuis le disque
    del app.JOBS[j2]
    assert app.restaurer_job(j2, dossier) and client.get(f"/api/job/{j2}").json()["state"] == "fini"
    ch = {"0": 2, "bulles": 1}
    assert client.post("/api/apply", json={"job": j1, "choices": ch}).status_code == 200
    assert client.post("/api/apply", json={"job": j2, "choices": ch}).status_code == 200
    assert np.array_equal(_composite(p1), _composite(p2))
    assert not os.path.exists(dossier)                                  # applique : les fichiers sont supprimes


# ---------------- file d'attente (logique seule) ----------------
class Faux:
    """Fonctions de travail factices pour FileAttente."""
    def __init__(self, sans_texte=(), en_erreur=()):
        self.jobs, self.ranges, self.appliques, self.restaures = {}, [], [], []
        self.sans_texte, self.en_erreur = set(sans_texte), set(en_erreur)

    def detecter(self, path, opts, png=None):
        return None if path in self.sans_texte and png is None else np.ones((4, 4), np.uint8)

    def generer(self, path, masque, reglages, sur_id):
        jid = f"j{len(self.jobs)}"
        sur_id(jid)
        self.jobs[jid] = dict(state="erreur" if path in self.en_erreur else "fini", message="ok")
        return jid

    def ranger(self, jid, dossier):
        os.makedirs(dossier); self.ranges.append(jid)

    def appliquer(self, jid, dest):
        self.appliques.append(jid); self.jobs[jid]["libere"] = True
        return dict(zones=2, bulles=1, copie=None)

    def restaurer(self, jid, dossier):
        self.restaures.append(jid); return os.path.isdir(dossier)

    def annuler_job(self, jid, liberer=False):
        self.jobs[jid]["annuler"] = True

    def file(self, dossier):
        return FA.FileAttente(str(dossier), self.detecter, self.generer, self.ranger, self.appliquer,
                              self.restaurer, self.jobs.get, self.annuler_job)


def _lancer(f, eid):
    e = next(x for x in f.entrees if x["id"] == eid)
    e["etat"] = "en cours"
    f.traiter(e)
    return next(x for x in f.etat() if x["id"] == eid)


def test_file_preparer(tmp_path):
    fx = Faux(sans_texte={"b.psd"}, en_erreur={"c.psd"})
    f = fx.file(tmp_path)
    eid = f.ajouter(["a.psd", "b.psd", "c.psd", "d.psd"], dict(mode="preparer", qualite="normal"),
                    masques={"d.psd": b"png"})
    e = _lancer(f, eid)
    assert e["etat"] == "terminée" and [p["etat"] for p in e["pages"]] == ["prête", "rien", "erreur", "prête"]
    assert fx.ranges == ["j0", "j2"] and not fx.appliques
    assert os.path.isfile(tmp_path / eid / "masque3.png")
    fx.jobs["j0"]["libere"] = True                                       # appliquee depuis l'app
    assert [p["etat"] for p in f.etat()[0]["pages"]][0] == "enregistrée"
    # reprise : seule la page en erreur est refaite
    fx.en_erreur.clear(); f.reprendre(eid)
    e = _lancer(f, eid)
    assert [p["etat"] for p in e["pages"]] == ["enregistrée", "rien", "prête", "prête"]


def test_file_appliquer(tmp_path):
    fx = Faux()
    f = fx.file(tmp_path)
    eid = f.ajouter(["a.psd", "b.psd"], dict(mode="appliquer", qualite="rapide", dest=""))
    e = _lancer(f, eid)
    assert [p["etat"] for p in e["pages"]] == ["enregistrée"] * 2 and fx.appliques == ["j0", "j1"]
    assert not fx.ranges and "2 zone(s)" in e["pages"][0]["message"]


def test_file_persistance_et_redemarrage(tmp_path):
    fx = Faux()
    f = fx.file(tmp_path)
    e1 = f.ajouter(["a.psd"], dict(mode="preparer")); _lancer(f, e1)
    e2 = f.ajouter(["b.psd", "c.psd"], dict(mode="preparer"))
    e = next(x for x in f.entrees if x["id"] == e2)                      # l'app s'arrete au milieu du chapitre
    e["etat"] = "en cours"; e["pages"][0]["etat"] = "génération"; f._sauver()
    e3 = f.ajouter(["d.psd"], dict(mode="preparer"))
    g = fx.file(tmp_path)                                                # redemarrage
    etats = {x["id"]: x for x in g.etat()}
    assert fx.restaures == ["j0"] and etats[e1]["pages"][0]["etat"] == "prête"
    assert etats[e2]["etat"] == "interrompue" and etats[e2]["pages"][0]["etat"] == "en attente"
    assert etats[e3]["etat"] == "en attente"                             # pas encore commence : reste dans la file
    g.reprendre(e2)
    assert [p["etat"] for p in _lancer(g, e2)["pages"]] == ["prête", "prête"]


def test_file_annuler_et_retirer(tmp_path):
    fx = Faux()
    f = fx.file(tmp_path)
    eid = f.ajouter(["a.psd", "b.psd"], dict(mode="preparer"))
    f.annuler(eid)
    assert f.etat()[0]["etat"] == "annulée"
    # annulation pendant la generation : la page en cours s'arrete, les suivantes ne sont pas faites
    eid2 = f.ajouter(["c.psd", "d.psd"], dict(mode="preparer"))
    gen = fx.generer

    def generer_puis_annuler(path, masque, reglages, sur_id):
        jid = gen(path, masque, reglages, sur_id)
        f.annuler(eid2)
        fx.jobs[jid]["state"] = "erreur" if fx.jobs[jid].get("annuler") else "fini"
        return jid
    fx.generer = generer_puis_annuler
    f.generer = generer_puis_annuler
    e = _lancer(f, eid2)
    assert e["etat"] == "annulée" and [p["etat"] for p in e["pages"]] == ["annulée", "annulée"]
    f.retirer(eid)
    assert not os.path.exists(tmp_path / eid) and [x["id"] for x in f.etat()] == [eid2]


# ---------------- file d'attente (avec l'app, mode bulles : sans modele) ----------------
def _attendre_chapitre(client, eid):
    for _ in range(400):
        e = next(x for x in client.get("/api/file").json()["entrees"] if x["id"] == eid)
        if e["etat"] not in ("en attente", "en cours"):
            return e
        time.sleep(0.05)
    raise AssertionError("chapitre bloque")


def test_api_file_appliquer(client, tmp_path):
    p = _psd_bulle(str(tmp_path / "p.psd")); out = tmp_path / "sortie"; out.mkdir()
    r = client.post("/api/file", json={"paths": [p], "masques": {p: _png(400, 600, [95, 195, 305, 235])},
                                       "qualite": "bulles", "mode": "appliquer", "dest": str(out)})
    e = _attendre_chapitre(client, r.json()["id"])
    assert e["etat"] == "terminée" and e["pages"][0]["etat"] == "enregistrée", e
    assert (_composite(p)[205:225, 110:290] == 255).all() and (out / "p.psd").is_file()


def test_api_file_preparer_puis_appliquer(client, tmp_path, monkeypatch):
    import app
    app.DETECT_CACHE.clear()
    p1, p2 = _psd_bulle(str(tmp_path / "1.psd")), _psd_bulle(str(tmp_path / "2.psd"))
    t = np.zeros((600, 400), np.uint8); t[198:233, 98:303] = 255
    monkeypatch.setattr(M, "detect_text", lambda base, sfx=False, **k: t.copy())    # p2 : detection
    monkeypatch.setattr(M, "detect_tags", lambda base: (np.zeros_like(t), 0))
    r = client.post("/api/file", json={"paths": [p1, p2], "masques": {p1: _png(400, 600, [95, 195, 305, 235])},
                                       "qualite": "bulles", "mode": "preparer"})
    e = _attendre_chapitre(client, r.json()["id"])
    assert [x["etat"] for x in e["pages"]] == ["prête", "prête"], e
    avant = _composite(p1)
    jid = e["pages"][0]["job"]
    assert os.path.isfile(os.path.join(app.ATTENTE_DIR, e["id"], jid, "bulles.npz"))
    assert client.get(f"/api/job/{jid}/bulles.png").status_code == 200
    assert np.array_equal(_composite(p1), avant)                        # rien n'est ecrit avant le choix
    assert client.post("/api/apply", json={"job": jid, "choices": {"bulles": 1}}).status_code == 200
    assert (_composite(p1)[205:225, 110:290] == 255).all()
    e = client.get("/api/file").json()["entrees"][0]
    assert [x["etat"] for x in e["pages"]] == ["enregistrée", "prête"]
    assert client.delete(f"/api/file/{e['id']}").status_code == 200
    assert not os.path.exists(os.path.join(app.ATTENTE_DIR, e["id"]))


def test_api_file_erreurs(client, tmp_path):
    p = _psd_bulle(str(tmp_path / "p.psd"))
    assert client.post("/api/file", json={"paths": ["C:/n/existe/pas.psd"]}).status_code == 400
    assert client.post("/api/file", json={"paths": [p], "qualite": "ultra"}).status_code == 400
    assert client.post("/api/file", json={"paths": [p], "mode": "?"}).status_code == 400
    assert client.post("/api/file", json={"paths": [p], "dest": "C:/n/existe/pas"}).status_code == 400
    assert client.post("/api/file/inconnu/annuler").status_code == 404
    assert client.delete("/api/file/inconnu").status_code == 404
