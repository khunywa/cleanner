"""Aucune copie de PSD ne doit rester sur le disque une fois la page fermee."""
import glob, os, tempfile
import pytest
import app
from test_file_et_decor import client, _faux_modeles, _psd_bulle   # noqa: F401


@pytest.fixture
def depot(client, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "WORK", str(tmp_path / "fichiers"))
    data = open(_psd_bulle(str(tmp_path / "01.psd")), "rb").read()
    return client, lambda: client.put("/api/upload?name=01.psd", content=data).json()["path"]


def fermer(c, p):
    return c.post("/api/upload/fermer", json={"paths": [p]}).json()["supprimees"]


def test_copie_supprimee_a_la_fermeture(depot):
    c, deposer = depot
    p = deposer()
    assert os.path.isfile(p)
    assert fermer(c, p) == 1 and os.listdir(app.WORK) == []


def test_resultat_non_recupere_garde(depot):
    c, deposer = depot
    p = deposer(); app._a_recuperer(p, True)
    c.get("/api/download", params={"path": p, "garder": 1})      # lecture avant reecriture : pas encore recupere
    assert fermer(c, p) == 0 and os.path.isfile(p)
    app.purge_work()
    assert os.path.isfile(p)
    c.post("/api/upload/recupere", json={"paths": [p]})
    assert fermer(c, p) == 1 and not os.path.exists(p)
    p = deposer(); app._a_recuperer(p, True)
    c.get("/api/download", params={"path": p})                   # telechargement : recupere
    assert fermer(c, p) == 1


def test_appliquer_marque_le_resultat(depot, monkeypatch):
    _faux_modeles(monkeypatch, [])
    c, deposer = depot
    p = deposer()
    m = app.np.zeros((600, 400), app.np.uint8); m[195:235, 95:305] = 255
    jid = app.creer_job(p, m, "rapide", fil=False)
    assert app.JOBS[jid]["state"] == "fini", app.JOBS[jid]
    app.appliquer_job(jid, {"0": 1})
    assert fermer(c, p) == 0
    c.get("/api/download", params={"path": p})
    assert fermer(c, p) == 1


def test_copie_en_cours_ou_en_file_gardee(depot, monkeypatch):
    c, deposer = depot
    p = deposer()
    monkeypatch.setitem(app.JOBS, "x", dict(path=p, state="en cours"))
    assert fermer(c, p) == 0
    app.JOBS.pop("x")
    f = app.file_attente(); etat = [dict(pages=[dict(path=p, etat="prête")])]
    monkeypatch.setattr(f, "etat", lambda: etat)
    assert fermer(c, p) == 0
    etat[0]["pages"][0]["etat"] = "enregistrée"
    assert fermer(c, p) == 1


def test_demarrage_et_fichiers_de_l_utilisateur(depot, tmp_path):
    c, deposer = depot
    deposer(); deposer()
    perso = os.path.join(app.WORK, "perso"); os.makedirs(perso)
    open(os.path.join(perso, "a.psd"), "w").close()
    assert fermer(c, str(tmp_path / "01.psd")) == 0 and fermer(c, os.path.join(perso, "a.psd")) == 0
    app.purge_work()
    assert os.listdir(app.WORK) == ["perso"] and os.path.isfile(tmp_path / "01.psd")


def test_zip_temporaire_supprime(depot):
    c, deposer = depot
    avant = set(glob.glob(os.path.join(tempfile.gettempdir(), "clean_texte_*.zip")))
    r = c.get("/api/zip", params={"paths": app.json.dumps([deposer()])})
    assert r.status_code == 200 and r.content[:2] == b"PK"
    assert set(glob.glob(os.path.join(tempfile.gettempdir(), "clean_texte_*.zip"))) == avant
