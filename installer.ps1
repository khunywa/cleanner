# Installation de Clean Texte : environnement Python, PyTorch pour la carte graphique, dépendances, modèle de détection.
# Lancé par installer.bat. Peut être relancé sans risque : ce qui est déjà en place est gardé.
#
#   installer.bat                      détection automatique de la carte
#   installer.bat -Torch cuda          force PyTorch CUDA (NVIDIA)
#   installer.bat -Torch gfx110X-all   force PyTorch ROCm pour une famille AMD (gfx120X-all, gfx110X-all, gfx103X-all...)
#   installer.bat -Torch cpu           PyTorch sans carte graphique (seuls les modes sans SDXL seront utilisables)
#   installer.bat -Venv D:\envs\clean  environnement Python à cet endroit
#   installer.bat -ReinstallerTorch    réinstalle PyTorch même s'il est déjà là
param(
    [string]$Torch = "auto",
    [string]$Venv = "",
    [switch]$ReinstallerTorch
)
$ErrorActionPreference = "Stop"
$Projet = $PSScriptRoot
$DetecteurUrl = "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx"
$DetecteurSha = "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f"

function Etape($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor Cyan }
function Echec($t) { Write-Host ""; Write-Host "ERREUR : $t" -ForegroundColor Red; exit 1 }
function Essai($exe, [string[]]$arguments) {
    # vrai si la commande reussit ; sa sortie est jetee (PowerShell 5 transforme sinon le stderr redirige en erreur)
    $ancien = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & $exe @arguments *> $null } catch { }
    $ErrorActionPreference = $ancien
    return ($LASTEXITCODE -eq 0)
}
function Lancer($exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { Echec "la commande a échoué : $exe $($arguments -join ' ')" }
}

# ---------- 1. environnement Python ----------
Etape "Environnement Python"
$uv = (Get-Command uv -ErrorAction SilentlyContinue)
if (-not $Venv) {
    # le premier qui existe : .venv du projet, puis l'emplacement historique ; sinon .venv du projet
    $Venv = @((Join-Path $Projet ".venv"), (Join-Path $env:USERPROFILE "sdenv\.venv")) |
        Where-Object { Test-Path (Join-Path $_ "Scripts\python.exe") } | Select-Object -First 1
    if (-not $Venv) { $Venv = Join-Path $Projet ".venv" }
}
$Py = Join-Path $Venv "Scripts\python.exe"
if (Test-Path $Py) {
    Write-Host "Environnement existant : $Venv"
} else {
    Write-Host "Création de l'environnement : $Venv"
    if ($uv) {
        Lancer $uv.Source @("venv", "--python", "3.12", $Venv)      # uv télécharge Python 3.12 au besoin
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        if (-not (Essai "py" @("-3.12", "-c", "import sys"))) { Echec "Python 3.12 introuvable. Installe-le depuis https://www.python.org/downloads/ (ou installe uv : https://docs.astral.sh/uv/), puis relance." }
        Lancer "py" @("-3.12", "-m", "venv", $Venv)
    } else {
        Echec "ni uv ni le lanceur py ne sont installés. Installe Python 3.12 depuis https://www.python.org/downloads/ (ou uv : https://docs.astral.sh/uv/), puis relance."
    }
}
$version = & $Py -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ($version -ne "3.12") { Write-Host "Attention : Python $version (l'app est testée avec 3.12)." -ForegroundColor Yellow }

# pip, ou uv pip pour un environnement créé par uv (qui n'a pas pip)
$aPip = Essai $Py @("-m", "pip", "--version")
function Pip([string[]]$arguments) {
    if ($script:aPip) { Lancer $Py (@("-m", "pip", "install") + $arguments) }
    elseif ($uv) { Lancer $uv.Source (@("pip", "install", "--python", $Py) + $arguments) }
    else { Lancer $Py @("-m", "ensurepip"); $script:aPip = $true; Lancer $Py (@("-m", "pip", "install") + $arguments) }
}

# ---------- 2. PyTorch selon la carte graphique ----------
Etape "PyTorch"
$cartes = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name })
Write-Host "Carte(s) graphique(s) : $($cartes -join ', ')"
if ($Torch -eq "auto") {
    $Torch = "cpu"
    foreach ($c in $cartes) {
        if ($c -match "NVIDIA") { $Torch = "cuda"; break }
        if ($c -match "Radeon.*RX\s*9\d{3}") { $Torch = "gfx120X-all"; break }   # RDNA 4
        if ($c -match "Radeon.*RX\s*7\d{3}") { $Torch = "gfx110X-all"; break }   # RDNA 3
        if ($c -match "Radeon.*RX\s*6\d{3}") { $Torch = "gfx103X-all"; break }   # RDNA 2
    }
}
switch -Regex ($Torch) {
    "^cuda$" { $index = "https://download.pytorch.org/whl/cu128"; $quoi = "CUDA (NVIDIA)" }
    "^cpu$"  { $index = "https://download.pytorch.org/whl/cpu"; $quoi = "CPU seulement" }
    "^gfx"   { $index = "https://repo.amd.com/rocm/whl/$Torch/"; $quoi = "ROCm $Torch (AMD)" }
    default  { Echec "valeur de -Torch inconnue : $Torch (auto, cuda, cpu ou une famille AMD comme gfx120X-all)" }
}
if ($Torch -eq "cpu") {
    Write-Host "Aucune carte NVIDIA ou AMD Radeon RX 6000 à 9000 reconnue : PyTorch sans GPU." -ForegroundColor Yellow
    Write-Host "Les modes Bulles blanches et fonds simples marchent ; SDXL (Rapide/Normal/Max) demande une carte graphique."
    Write-Host "Si ta carte est prise en charge, relance avec -Torch cuda ou -Torch <famille AMD>."
}
if ((Essai $Py @("-c", "import torch")) -and -not $ReinstallerTorch) {
    $tv = & $Py -c "import torch; print(torch.__version__)"
    Write-Host "PyTorch déjà installé ($tv) : gardé. (-ReinstallerTorch pour le remplacer)"
} else {
    Write-Host "Installation de PyTorch $quoi depuis $index (plusieurs Go)…"
    Pip @("--index-url", $index, "torch", "torchvision")
}

# ---------- 3. autres dépendances ----------
Etape "Dépendances"
Pip @("-r", (Join-Path $Projet "requirements.txt"))
Pip @("--no-deps", "simple-lama-inpainting", "onnx2torch")

# ---------- 4. modèle de détection ----------
Etape "Modèle de détection du texte"
$det = Join-Path $Projet "models\comictextdetector.pt.onnx"
function HashOk { (Test-Path $det) -and ((Get-FileHash $det -Algorithm SHA256).Hash.ToLower() -eq $DetecteurSha) }
if (HashOk) {
    Write-Host "Déjà présent : $det"
} else {
    Write-Host "Téléchargement de comictextdetector.pt.onnx (95 Mo)…"
    $tmp = "$det.part"
    $ProgressPreference = "SilentlyContinue"   # la barre de progression de PowerShell 5 ralentit fortement le téléchargement
    Invoke-WebRequest -Uri $DetecteurUrl -OutFile $tmp -UseBasicParsing
    Move-Item -Force $tmp $det
    if (-not (HashOk)) { Remove-Item $det; Echec "le fichier téléchargé n'a pas l'empreinte attendue ; réessaie plus tard." }
    Write-Host "OK"
}

# ---------- 5. vérification ----------
Etape "Vérification"
Push-Location $Projet
try {
    Lancer $Py @("-c", "import moteur, torch; g = torch.cuda.is_available(); print('Moteur OK. GPU :', torch.cuda.get_device_name(0) if g else 'aucun (CPU)')")
} finally { Pop-Location }

Write-Host ""
Write-Host "Installation terminée." -ForegroundColor Green
Write-Host "Lance l'app avec lancer_app.bat. Au premier usage, SDXL Inpainting (~7 Go), LaMa et Florence-2 se téléchargent tout seuls."
