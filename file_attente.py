"""File d'attente : des chapitres entiers traites l'un apres l'autre par le serveur, sans le navigateur.

On ajoute un chapitre (une liste de PSD + les reglages du moment) et on peut fermer l'onglet : la nuit, le serveur
detecte (sauf pour les pages dont le masque a ete envoye avec le chapitre), genere, puis selon le mode :
  - "preparer"  : les versions de chaque page sont rangees sur disque ; le lendemain, on ouvre le chapitre dans
                  l'app et on choisit les versions comme d'habitude ;
  - "appliquer" : la version 1 de chaque zone est ecrite directement dans le PSD (et copiee dans le dossier de
                  sortie s'il est donne).
A la fin d'un chapitre, une notification Windows est affichee (CLEAN_NOTIF=0 pour la couper).
L'etat est enregistre dans file_attente/etat.json : apres un redemarrage de l'app, les pages preparees restent
disponibles et un chapitre interrompu peut etre relance.

Le travail sur chaque page (detection, generation, rangement, application) est fourni par app.py : ce module ne
gere que l'ordre, l'etat et la persistance."""
import json, os, shutil, subprocess, threading, time, uuid
from xml.sax.saxutils import escape

ETATS_FINIS = ("terminée", "annulée", "interrompue")


class FileAttente:
    def __init__(self, dossier, detecter, generer, ranger, appliquer, restaurer, etat_job, annuler_job):
        """detecter(path, opts) -> masque ou None ; generer(path, masque, reglages) -> id de generation, au retour
        elle est finie ; ranger(jid, dossier) ; appliquer(jid, dest) -> dict ; restaurer(jid, dossier) -> bool ;
        etat_job(jid) -> dict ou None ; annuler_job(jid)."""
        self.dossier = dossier
        self.detecter, self.generer, self.ranger, self.appliquer = detecter, generer, ranger, appliquer
        self.restaurer, self.etat_job, self.annuler_job = restaurer, etat_job, annuler_job
        self.entrees = []
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.courant = None          # (entree, page) en cours
        self._fil = None
        os.makedirs(dossier, exist_ok=True)
        self._charger()

    # ---------- persistance ----------
    def _fichier(self):
        return os.path.join(self.dossier, "etat.json")

    def _charger(self):
        try:
            with open(self._fichier(), encoding="utf-8") as f:
                self.entrees = json.load(f)
        except (OSError, ValueError):
            self.entrees = []
        for e in self.entrees:
            if e["etat"] == "en cours":           # l'app a ete fermee pendant le travail
                e["etat"] = "interrompue"; e["fin"] = time.time()
            for pg in e["pages"]:
                if pg["etat"] in ("détection", "génération"):
                    pg["etat"] = "en attente"; pg["message"] = "interrompue"
                if pg["etat"] == "prête" and not self.restaurer(pg["job"], self._dossier_job(e, pg["job"])):
                    pg["etat"] = "erreur"; pg["message"] = "résultats introuvables"
        self.purger()
        self._sauver()

    def _sauver(self):
        tmp = self._fichier() + ".tmp"
        with self.lock:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.entrees, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self._fichier())

    def _dossier_entree(self, e):
        return os.path.join(self.dossier, e["id"])

    def _dossier_job(self, e, jid):
        return os.path.join(self._dossier_entree(e), jid)

    def purger(self, jours=7):
        """Retire les chapitres finis depuis plus de `jours` jours (et leurs resultats sur disque)."""
        limite = time.time() - jours * 86400
        with self.lock:
            for e in [e for e in self.entrees if e["etat"] in ETATS_FINIS and (e.get("fin") or time.time()) < limite]:
                self._retirer(e)

    # ---------- commandes ----------
    def ajouter(self, paths, reglages, masques=None, nom=""):
        """reglages : opts (detection), qualite, prompt, prompt_auto, mode ("preparer"/"appliquer"), dest.
        masques : {path: PNG (bytes)} des pages dont le masque est deja fait."""
        e = dict(id=uuid.uuid4().hex[:8], nom=nom or _nom_chapitre(paths), cree=time.time(), debut=None, fin=None,
                 etat="en attente", reglages=reglages, message="",
                 pages=[dict(path=p, etat="en attente", job=None, message="", masque=False) for p in paths])
        os.makedirs(self._dossier_entree(e), exist_ok=True)
        for i, pg in enumerate(e["pages"]):
            png = (masques or {}).get(pg["path"])
            if png:
                with open(os.path.join(self._dossier_entree(e), f"masque{i}.png"), "wb") as f:
                    f.write(png)
                pg["masque"] = True
        with self.cond:
            self.entrees.append(e)
            self._sauver()
            self.cond.notify_all()
        return e["id"]

    def _trouver(self, eid):
        e = next((x for x in self.entrees if x["id"] == eid), None)
        if e is None:
            raise KeyError(eid)
        return e

    def annuler(self, eid):
        """Arrete un chapitre : la page en cours est abandonnee, les pages deja pretes le restent."""
        with self.cond:
            e = self._trouver(eid)
            if e["etat"] in ETATS_FINIS:
                return
            e["annuler"] = True
            if e["etat"] == "en attente":
                self._finir(e, "annulée", notifier=False)
            elif self.courant and self.courant[0] is e and self.courant[1].get("job"):
                self.annuler_job(self.courant[1]["job"])
            self._sauver()

    def reprendre(self, eid):
        """Relance les pages non traitees (ou en erreur) d'un chapitre annule, interrompu ou termine."""
        with self.cond:
            e = self._trouver(eid)
            if e["etat"] not in ETATS_FINIS:
                return
            for pg in e["pages"]:
                if pg["etat"] in ("en attente", "annulée", "erreur") and pg["message"] != "résultats introuvables":
                    pg["etat"] = "en attente"; pg["message"] = ""
            e.pop("annuler", None); e["etat"] = "en attente"; e["fin"] = None; e["message"] = ""
            self._sauver()
            self.cond.notify_all()

    def retirer(self, eid):
        """Supprime un chapitre qui ne tourne pas, avec ses resultats non appliques."""
        with self.cond:
            e = self._trouver(eid)
            if e["etat"] == "en cours":
                raise ValueError("Chapitre en cours : annule-le d'abord")
            self._retirer(e)
            self._sauver()

    def _retirer(self, e):
        for pg in e["pages"]:
            j = self.etat_job(pg["job"]) if pg.get("job") else None
            if j is not None and pg["etat"] == "prête":
                self.annuler_job(pg["job"], liberer=True)
        shutil.rmtree(self._dossier_entree(e), ignore_errors=True)
        self.entrees.remove(e)

    def etat(self):
        """Copie de l'etat pour l'interface ; l'etat des pages pretes suit leur generation (appliquee depuis
        l'app, remplacee par une nouvelle generation...)."""
        with self.lock:
            out = json.loads(json.dumps(self.entrees))
            courant = self.courant
        for e in out:
            e.pop("annuler", None)
            for pg in e["pages"]:
                if pg["etat"] == "prête" and pg.get("job"):
                    j = self.etat_job(pg["job"])
                    if j is None or j.get("libere"):
                        pg["etat"] = "enregistrée" if j is not None else "remplacée"
            if courant and courant[0]["id"] == e["id"] and courant[1].get("job"):
                j = self.etat_job(courant[1]["job"]) or {}
                e["progression"] = dict(page=courant[1]["path"], done=j.get("done", 0), total=j.get("total", 1),
                                        message=j.get("message", ""))
        return out

    # ---------- travail ----------
    def demarrer(self):
        if self._fil is None:
            self._fil = threading.Thread(target=self._boucle, daemon=True, name="file_attente")
            self._fil.start()

    def _boucle(self):
        while True:
            with self.cond:
                e = next((x for x in self.entrees if x["etat"] == "en attente"), None)
                if e is None:
                    self.cond.wait()
                    continue
                e["etat"] = "en cours"; e["debut"] = e["debut"] or time.time()
                self._sauver()
            try:
                self.traiter(e)
            except Exception as ex:   # ne doit jamais arriver : la file continue avec le chapitre suivant
                with self.lock:
                    e["message"] = f"Erreur : {ex}"
                    self._finir(e, "interrompue")

    def traiter(self, e):
        """Traite toutes les pages en attente d'un chapitre (appele par le fil de la file, ou par les tests)."""
        r = e["reglages"]
        for i, pg in enumerate(e["pages"]):
            if e.get("annuler"):
                break
            if pg["etat"] != "en attente":
                continue
            with self.lock:
                self.courant = (e, pg); pg["etat"] = "détection"; pg["message"] = ""; pg["job"] = None
                self._sauver()
            t0 = time.time()
            try:
                masque = self._masque(e, i, pg)
                if masque is None:
                    pg["etat"] = "rien"; pg["message"] = "aucun texte détecté"
                    continue
                if e.get("annuler"):
                    pg["etat"] = "annulée"
                    break
                pg["etat"] = "génération"
                jid = self.generer(pg["path"], masque, r, lambda jid: pg.__setitem__("job", jid))
                pg["job"] = jid
                j = self.etat_job(jid) or {}
                if j.get("state") != "fini":
                    pg["etat"] = "annulée" if e.get("annuler") else "erreur"; pg["message"] = j.get("message", "")
                elif r.get("mode") == "appliquer":
                    res = self.appliquer(jid, r.get("dest", ""))
                    pg["etat"] = "enregistrée"
                    pg["message"] = f"{res['zones']} zone(s), {res['bulles']} bulle(s)" + (" · copiée" if res.get("copie") else "")
                else:
                    self.ranger(jid, self._dossier_job(e, jid))
                    pg["etat"] = "prête"; pg["message"] = j.get("message", "")
            except Exception as ex:
                pg["etat"] = "erreur"; pg["message"] = str(getattr(ex, "detail", ex))
            finally:
                pg["duree"] = round(time.time() - t0)
                with self.lock:
                    self.courant = None
                    self._sauver()
        with self.lock:
            if e.get("annuler"):
                for pg in e["pages"]:
                    if pg["etat"] == "en attente":
                        pg["etat"] = "annulée"
                self._finir(e, "annulée", notifier=False)
            else:
                self._finir(e, "terminée")

    def _masque(self, e, i, pg):
        f = os.path.join(self._dossier_entree(e), f"masque{i}.png")
        if pg.get("masque") and os.path.isfile(f):
            with open(f, "rb") as fh:
                return self.detecter(pg["path"], e["reglages"].get("opts", {}), png=fh.read())
        return self.detecter(pg["path"], e["reglages"].get("opts", {}))

    def _finir(self, e, etat, notifier=True):
        e["etat"] = etat; e["fin"] = time.time(); e.pop("annuler", None)
        n = {}
        for pg in e["pages"]:
            n[pg["etat"]] = n.get(pg["etat"], 0) + 1
        e["message"] = e["message"] or ", ".join(f"{v} {k}" for k, v in n.items())
        self._sauver()
        if notifier:
            notifier_windows(f"Clean Texte : {e['nom']}", f"Chapitre {etat} : {e['message']}")


def _nom_chapitre(paths):
    if not paths:
        return "Chapitre vide"
    d = os.path.basename(os.path.dirname(os.path.abspath(paths[0])))
    return f"{d} ({len(paths)} page{'s' if len(paths) > 1 else ''})"


def notifier_windows(titre, texte):
    """Notification Windows (centre de notifications), sans dependance : PowerShell et l'API WinRT des toasts,
    sous l'identite de PowerShell. Ne fait rien hors de Windows ou avec CLEAN_NOTIF=0 ; une erreur est ignoree."""
    if os.name != "nt" or os.environ.get("CLEAN_NOTIF") == "0":
        return
    script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null;"
        "$x = New-Object Windows.Data.Xml.Dom.XmlDocument;"
        "$x.LoadXml(\"<toast><visual><binding template='ToastGeneric'><text>$env:CT_TITRE</text><text>$env:CT_TEXTE</text>"
        "</binding></visual></toast>\");"
        "$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($id).Show("
        "[Windows.UI.Notifications.ToastNotification]::new($x))")
    env = dict(os.environ, CT_TITRE=escape(titre, {'"': "&quot;"}), CT_TEXTE=escape(texte, {'"': "&quot;"}))
    try:
        subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError:
        pass
