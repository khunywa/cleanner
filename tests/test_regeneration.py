"""Tout le masque passe par SDXL, "+ 6 versions" par zone, et plus aucune trace de la detection."""
import io
import numpy as np
from PIL import Image
import app
import moteur as M
from test_file_et_decor import client, _faux_modeles   # noqa: F401


def test_tout_le_masque_va_a_sdxl_et_apercu_transparent(client, monkeypatch):
    _faux_modeles(monkeypatch, [])
    base = np.full((600, 600, 3), 255, np.uint8)              # page blanche : rien n'est rempli sans SDXL
    m = np.zeros((600, 600), np.uint8); m[250:300, 150:450] = 255
    monkeypatch.setattr(app, "get_doc", lambda p: {"base": base})
    jid = app.creer_job("x.psd", m, "normal", fil=False)
    try:
        assert app.job(jid)["state"] == "fini" and len(app.job(jid)["zones"]) == 1
        im = Image.open(io.BytesIO(client.get(f"/api/job/{jid}/0/1.png").content))
        assert im.getchannel("A").getextrema() == (0, 255)
    finally:
        app.JOBS.pop(jid)


def test_plus_de_detection(client):
    for nom in ("detect_text", "detect_tags", "split_bubbles", "bulles_blanches"):
        assert not hasattr(M, nom)
    assert client.post("/api/detect", json={"path": "x"}).status_code == 404
    assert client.get("/api/ignore").status_code == 404
    page = client.get("/")
    assert "+ 6 versions" in page.text and page.headers["cache-control"] == "no-store"
    assert not any(t in page.text for t in ("Détecter", "détection", "ulles", "detectOpts"))


def test_regenerer_zone_sur_disque(tmp_path, monkeypatch):
    jid = "test-regen"; base = np.zeros((160, 160, 3), np.uint8)
    a = np.zeros((160, 160), np.float32); a[15:25, 15:25] = 1
    j = app.JOBS[jid] = dict(state="fini", message="", done=0, total=1, eta=None, path="t.psd",
                             zones=[dict(x=0, y=0, side=160, seeds=[1, 2], decor=None, prompt="sky")],
                             data=[dict(x=0, y=0, side=160, crop=base, alpha=a, res={1: base + 1, 2: base + 2})])
    monkeypatch.setattr(app, "get_doc", lambda path: {"base": base})
    recu = []

    def generate(base, z, seeds, qualite, prompt, on_step=None):
        recu.append((list(seeds), qualite, prompt)); on_step()
        return base, a, {s: np.full((160, 160, 3), s, np.uint8) for s in seeds}
    monkeypatch.setattr(M, "generate_zone", generate)
    try:
        app.stocker_job(jid, str(tmp_path))
        j["regen"] = dict(state="en cours", done=0)
        app._regenerer(jid, 0)
        assert j["regen"]["state"] == "fini", j["regen"]
        assert recu == [([3, 4, 5, 6, 7, 8], "max", "sky")] and j["zones"][0]["seeds"] == list(range(1, 9))
        del app.JOBS[jid]
        assert app.restaurer_job(jid, str(tmp_path)) and app._graines(app.JOBS[jid], 0) == list(range(1, 9))
        assert (app._zone(app.JOBS[jid], 0, [1])["res"][1] == 1).all()   # anciennes versions gardees
    finally:
        app.JOBS.pop(jid, None)
