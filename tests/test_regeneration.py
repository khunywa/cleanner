import numpy as np
import pytest
import app
import moteur as M
from test_moteur import _fenetre_systeme


def test_systeme_peut_aller_a_sdxl():
    base, mask = _fenetre_systeme(100)
    art, (_, _, _, simples) = M.classer_bulles(base, mask, systeme_ia=True)
    assert art.any() and not simples
    art, (_, _, _, simples) = M.classer_bulles(base, mask, systeme_ia=False)
    assert not art.any() and simples


def test_systeme_bleu_degrade_et_aplat():
    base, m = _fenetre_systeme(100)
    m[90:120, 100:400] = 255
    base[:170] = [116, 161, 226]
    base[90:120, 100:400] = 255
    art, (_, _, n, simples) = M.classer_bulles(base, m, systeme_ia=True)
    assert np.array_equal(art, m) and not n and not simples


def test_forcer_tout_et_apercu_transparent(monkeypatch):
    from test_file_et_decor import _faux_modeles
    from fastapi.testclient import TestClient
    from PIL import Image
    import io
    _faux_modeles(monkeypatch, [])
    base, m = _fenetre_systeme(100)
    base[:] = 255
    monkeypatch.setattr(app, "get_doc", lambda p: {"base": base})
    client = TestClient(app.app)
    jid = app.creer_job("force.psd", m, "normal", fil=False, tout_sdxl=True)
    try:
        j = app.job(jid)
        assert j["state"] == "fini" and len(j["zones"]) == 1 and not j["nbulles"]
        im = Image.open(io.BytesIO(client.get(f"/api/job/{jid}/0/1.png").content))
        assert im.getchannel("A").getextrema() == (0, 255)
        page = client.get("/")
        assert "+ 6 versions" in page.text and "Forcer l'IA" in page.text
        assert page.headers["cache-control"] == "no-store"
    finally:
        app.JOBS.pop(jid)


def exemple_job():
    a = np.zeros((160, 160), np.float32)
    a[15:25, 15:25] = 1
    a[110:120, 110:120] = 1
    return dict(state="fini", message="Terminé", done=0, total=1, eta=None,
                path="test.psd", nbulles=2, zones=[], data=[],
                bulles=dict(x=0, y=0, rgb=np.full((160, 160, 3), 100, np.float32),
                            alpha=a, count=2))


def test_choix_individuels_et_restauration(tmp_path):
    jid = "test-regions"
    j = app.JOBS[jid] = exemple_job()
    try:
        assert len(app._liste_regions(j)) == 2
        patches = app._patch_bulles(j, {"bulles": 1, "b:0": 0, "b:1": 1})
        assert len(patches) == 1
        app.stocker_job(jid, str(tmp_path))
        del app.JOBS[jid]
        assert app.restaurer_job(jid, str(tmp_path))
        assert len(app._patch_bulles(app.JOBS[jid], {"bulles": 1, "b:0": 0})) == 1
    finally:
        app.JOBS.pop(jid, None)


def test_regenerer_region_et_zone_sur_disque(tmp_path, monkeypatch):
    jid = "test-regen"
    j = app.JOBS[jid] = exemple_job()
    base = np.zeros((160, 160, 3), np.uint8)
    monkeypatch.setattr(app, "get_doc", lambda path: {"base": base})

    def generate(base, z, seeds, quality, prompt, on_step=None, ia="sdxl"):
        x, y, side, mask = z
        return (base[y:y+side, x:x+side].copy(), mask.astype(np.float32)/255,
                {s: np.full((side, side, 3), s, np.uint8) for s in seeds})

    monkeypatch.setattr(M, "generate_zone", generate)
    try:
        app.stocker_job(jid, str(tmp_path))
        j["regen"] = dict(state="en cours", done=0)
        app._regenerer(jid, "region", 0)
        assert j["regen"]["state"] == "fini", j["regen"]
        assert j["forcees"] == [0] and len(j["zones"]) == 1
        j["regen"] = dict(state="en cours", done=0)
        app._regenerer(jid, "zone", 0, "klein")
        assert j["regen"]["state"] == "fini"
        assert len(app._graines(j, 0)) == 12
        assert len(app._patch_bulles(j, {"bulles": 1})) == 1
        del app.JOBS[jid]
        assert app.restaurer_job(jid, str(tmp_path))
        assert len(app._graines(app.JOBS[jid], 0)) == 12
        assert app.JOBS[jid]["zones"][0]["ias"] == ["sdxl"] * 6 + ["klein"] * 6    # on sait quelle IA a fait quoi
    finally:
        app.JOBS.pop(jid, None)
