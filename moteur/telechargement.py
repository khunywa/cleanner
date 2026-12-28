"""Telecharge une IA dans le cache Hugging Face. Lance par ias.py dans son propre processus :
   python telechargement.py <depot> <pid de l'app> <motif> [<motif>...]
Ecrit "total <octets>" puis, en cas d'echec, "erreur <message>". S'arrete si l'app est fermee."""
import fnmatch, os, shutil, sys, threading, time


def dire(*a):
    print(*a, flush=True)


def taille(d):
    """Octets deja recus pour ce depot, fichiers ranges ailleurs dans le cache (liens) compris, une fois chacun."""
    vus = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.realpath(os.path.join(r, f))
            try:
                vus[p] = os.path.getsize(p)
            except OSError:
                pass
    return sum(vus.values())


def _surveiller(pid):
    import psutil
    while psutil.pid_exists(pid):
        time.sleep(3)
    os._exit(1)


def main(repo, pid, motifs):
    threading.Thread(target=_surveiller, args=(int(pid),), daemon=True).start()
    from huggingface_hub import HfApi, constants, snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        fs = [s for s in info.siblings if any(fnmatch.fnmatch(s.rfilename, m) for m in motifs)]
        total = sum(s.size or 0 for s in fs)
        dire("total", total)
        rac = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
        os.makedirs(rac, exist_ok=True)
        for r, _, l in os.walk(rac):          # morceaux d'un essai annule : Hugging Face ne sait pas les reprendre
            for f in l:
                if f.endswith(".incomplete"):
                    os.remove(os.path.join(r, f))
        manque = total - taille(rac) + 2 * 10**9 - shutil.disk_usage(rac).free
        if manque > 0:
            dire("erreur", f"Pas assez de place sur le disque : libère encore {manque / 1e9:.0f} Go.")
            return 1
        snapshot_download(repo, revision=info.sha, allow_patterns=list(motifs), max_workers=4)
        os.makedirs(os.path.join(rac, "refs"), exist_ok=True)
        with open(os.path.join(rac, "refs", "main"), "w", encoding="utf-8") as fh:
            fh.write(info.sha)
        return 0
    except GatedRepoError:
        dire("erreur", "Accès à demander : ouvre la page de cette IA avec ton compte Hugging Face, accepte sa licence, "
                       "puis relance le téléchargement.")
    except HfHubHTTPError as e:
        code = getattr(e.response, "status_code", "?")
        dire("erreur", "Hugging Face demande un compte : ajoute ta clé dans le menu." if code == 401
             else f"Hugging Face a répondu par une erreur ({code}). Réessaie plus tard.")
    except Exception as e:
        dire("erreur", f"Téléchargement interrompu ({type(e).__name__}). Vérifie ta connexion puis relance : il reprendra.")
    return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
