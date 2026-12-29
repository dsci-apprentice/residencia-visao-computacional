# rodar_pipeline.ps1
[CmdletBinding()]
param(
    [ValidateSet("val", "train", "test")]
    [string]$Split = "val",
    [string]$PesoYolo = "weights/yolo26n.pt",
    [string]$Device = "",
    [string]$DirPiloto = "runs/ft_pilot_fair_3ep",
    [switch]$PularPreparacaoBase,
    [switch]$PularBaseline,
    [switch]$ApenasConsolidar,
    [switch]$ForcarInstalarDeps,
    [switch]$AutoConfirmarPiloto
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$utf8 = [System.Text.UTF8Encoding]::new($false)
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$OutputEncoding = $utf8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

try { & chcp.com 65001 | Out-Null } catch {}

$Raiz = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Raiz

$VenvDir = Join-Path $Raiz ".venv"
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"
$ReqFile = Join-Path $Raiz "requirements.txt"
$ReqHashFile = Join-Path $VenvDir ".requirements.sha256"

function Resolver-PythonBootstrap {
    foreach ($cmd in @("py", "python", "python3")) {
        $found = Get-Command $cmd -ErrorAction SilentlyContinue
        if ($found) {
            if ($cmd -eq "py") { return @($found.Source, "-3") }
            return @($found.Source)
        }
    }
    throw "Nenhum interpretador Python encontrado no PATH para criar .venv."
}

if (-not (Test-Path -LiteralPath $PythonExe)) {
    Write-Host "`n=== Criando ambiente virtual (.venv) ===" -ForegroundColor Cyan
    $boot = Resolver-PythonBootstrap
    $bootExe = $boot[0]
    $bootArgs = @()
    if ($boot.Count -gt 1) { $bootArgs += $boot[1..($boot.Count - 1)] }
    $bootArgs += @("-m", "venv", $VenvDir)
    & $bootExe @bootArgs
    if ($LASTEXITCODE -ne 0) { throw "Falha ao criar .venv (exit code $LASTEXITCODE)" }
}

if (Test-Path -LiteralPath $ReqFile) {
    $hashAtual = (Get-FileHash -LiteralPath $ReqFile -Algorithm SHA256).Hash
    $hashSalvo = if (Test-Path -LiteralPath $ReqHashFile) { (Get-Content -LiteralPath $ReqHashFile -Raw).Trim() } else { "" }

    if ($ForcarInstalarDeps -or ($hashAtual -ne $hashSalvo)) {
        Write-Host "`n=== Instalando dependências (requirements.txt) ===" -ForegroundColor Cyan
        & $PythonExe -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw "Falha ao atualizar pip (exit code $LASTEXITCODE)" }
        & $PythonExe -m pip install -r $ReqFile
        if ($LASTEXITCODE -ne 0) { throw "Falha ao instalar requirements.txt (exit code $LASTEXITCODE)" }
        Set-Content -LiteralPath $ReqHashFile -Value $hashAtual -NoNewline -Encoding ascii
    }
}

$DeviceEfetivo = $Device.Trim()
if ([string]::IsNullOrWhiteSpace($DeviceEfetivo)) {
    $temCuda = (& $PythonExe -c "import torch; print('1' if torch.cuda.is_available() else '0')" 2>$null).Trim()
    $DeviceEfetivo = if ($temCuda -eq "1") { "0" } else { "cpu" }
}
$DevicePiloto = if ($DeviceEfetivo -eq "cpu") {
    "cpu"
} elseif ($DeviceEfetivo -eq "mps") {
    "mps"
} else {
    "cuda"
}
Write-Host "[device] baseline=$DeviceEfetivo | piloto=$DevicePiloto" -ForegroundColor DarkGray

$PesoYoloEfetivo = $PesoYolo
if (-not (Test-Path -LiteralPath (Join-Path $Raiz $PesoYoloEfetivo))) {
    $fallbackPeso = Join-Path $Raiz "weights\yolo26n.pt"
    if (Test-Path -LiteralPath $fallbackPeso) { $PesoYoloEfetivo = "weights/yolo26n.pt" }
}

function Invoke-Etapa {
    param([string]$Nome, [string]$Script, [string[]]$ArgsEtapa)
    $caminho = Join-Path $Raiz $Script
    if (-not (Test-Path -LiteralPath $caminho)) { throw "Script não encontrado: $Script" }
    Write-Host "`n=== $Nome ($Script) ===" -ForegroundColor Cyan
    & $PythonExe $caminho @ArgsEtapa
    if ($LASTEXITCODE -ne 0) { throw "Falha em $Script (exit code $LASTEXITCODE)" }
}

if (-not $ApenasConsolidar -and -not $PularBaseline) {
    Invoke-Etapa -Nome "Etapa 01 - Inspeção" -Script "01_inspecionar_wider_person.py" -ArgsEtapa @("--sem-exemplos")

    $resumoDataset = Join-Path $Raiz "outputs\wider_person_filtered\dataset_resumo.json"
    if (-not $PularPreparacaoBase -and -not (Test-Path -LiteralPath $resumoDataset)) {
        Invoke-Etapa -Nome "Etapa 02 - Dataset" -Script "02_preparar_dataset_person.py" -ArgsEtapa @()
    } else {
        Write-Host "`n[skip] Etapa 02 ignorada (dataset já preparado ou flag ativa)." -ForegroundColor Yellow
    }

    Invoke-Etapa -Nome "Etapa 03 - Inferência" -Script "03_inferencia_e_comparacao.py" -ArgsEtapa @("--split", $Split, "--peso-yolo", $PesoYoloEfetivo, "--device", $DeviceEfetivo)

    if ($Split -ne "test") {
        Invoke-Etapa -Nome "Etapa 04 - Métricas" -Script "04_avaliar_metricas.py" -ArgsEtapa @("--split", $Split)
    }

    Invoke-Etapa -Nome "Etapa 05 - Qualitativo" -Script "05_analise_qualitativa.py" -ArgsEtapa @("--split", $Split)
    Invoke-Etapa -Nome "Etapa 06 - HTML Baseline" -Script "06_consolidar_relatorio_html.py" -ArgsEtapa @("--split", $Split)
    Write-Host "`nBaseline 01->06 concluído." -ForegroundColor Green
} else {
    Write-Host "`n[skip] Baseline 01->06 ignorado." -ForegroundColor Yellow
}

if (-not $ApenasConsolidar) {
    $escolha = "n"
    if ($AutoConfirmarPiloto) {
        $escolha = "a"
    } else {
        Write-Host "`nDeseja rodar o fine-tuning piloto (07.1 / 07.2)?" -ForegroundColor Yellow
        Write-Host "  [a] Ambos (07.1 + 07.2)"
        Write-Host "  [1] Apenas 07.1 (YOLO26)"
        Write-Host "  [2] Apenas 07.2 (RF-DETR)"
        Write-Host "  [n] Não rodar (seguir para 08 se existir)"
        $escolha = (Read-Host "Escolha [a/1/2/n]").Trim().ToLowerInvariant()
    }

    switch ($escolha) {
        "a" {
            Invoke-Etapa -Nome "Etapa 07.1 - FT YOLO26" -Script "07.1_ft_yolo26_pilot.py" -ArgsEtapa @("--dir-saida", "$DirPiloto/yolo26", "--peso-base", $PesoYoloEfetivo, "--device", $DevicePiloto)
            Invoke-Etapa -Nome "Etapa 07.2 - FT RF-DETR" -Script "07.2_ft_rfdetr_pilot.py" -ArgsEtapa @("--dir-saida", "$DirPiloto/rfdetr", "--device", $DevicePiloto)
        }
        "1" {
            Invoke-Etapa -Nome "Etapa 07.1 - FT YOLO26" -Script "07.1_ft_yolo26_pilot.py" -ArgsEtapa @("--dir-saida", "$DirPiloto/yolo26", "--peso-base", $PesoYoloEfetivo, "--device", $DevicePiloto)
        }
        "2" {
            Invoke-Etapa -Nome "Etapa 07.2 - FT RF-DETR" -Script "07.2_ft_rfdetr_pilot.py" -ArgsEtapa @("--dir-saida", "$DirPiloto/rfdetr", "--device", $DevicePiloto)
        }
        default {
            Write-Host "Etapas 07.1 e 07.2 não executadas." -ForegroundColor DarkGray
        }
    }
}

$script08 = Join-Path $Raiz "08_consolidar_comparativo_pilot.py"
if (Test-Path -LiteralPath $script08) {
    if ($DirPiloto -ne "runs/ft_pilot_fair_3ep") {
        Write-Host "`n[aviso] 08_consolidar_comparativo_pilot.py ainda lê 'runs/ft_pilot_fair_3ep' por padrão." -ForegroundColor DarkYellow
    }
    Invoke-Etapa -Nome "Etapa 08 - Comparativo Pilot" -Script "08_consolidar_comparativo_pilot.py" -ArgsEtapa @("--dir-runs", "runs", "--dir-saida", "runs/comparativo_pilot_3ep")
} else {
    Write-Host "`n[skip] 08_consolidar_comparativo_pilot.py ainda não criado." -ForegroundColor DarkGray
}