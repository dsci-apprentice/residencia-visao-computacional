[CmdletBinding()]
param(
    [string]$Raiz = ".",
    [int]$ProfundidadeMax = 3,
    [string[]]$Ignorar = @(".venv", "__pycache__", ".git", ".pytest_cache", "node_modules", "outputs", "runs")
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$utf8Bom = [System.Text.UTF8Encoding]::new($true)
[Console]::OutputEncoding = $utf8NoBom
$OutputEncoding = $utf8NoBom

# Escapes Unicode para evitar corrupcao de encoding ao salvar o .ps1
$cUltimo = ([string][char]0x2514) + ([string][char]0x2500) + ([string][char]0x2500) + " "
$cMeio   = ([string][char]0x251C) + ([string][char]0x2500) + ([string][char]0x2500) + " "
$cBarra  = ([string][char]0x2502) + "   "
$cEspaco = "    "

function Walk-Arvore {
    param([string]$Dir, [string]$Prefixo, [int]$Nivel)
    if ($Nivel -gt $ProfundidadeMax) { return }

    $itens = @(Get-ChildItem -LiteralPath $Dir -Force |
        Where-Object { $Ignorar -notcontains $_.Name } |
        Sort-Object @{Expression = { -not $_.PSIsContainer }}, Name)

    for ($i = 0; $i -lt $itens.Count; $i++) {
        $item = $itens[$i]
        $ultimo = ($i -eq $itens.Count - 1)
        $conector = if ($ultimo) { $cUltimo } else { $cMeio }
        $script:linhas.Add("$Prefixo$conector$($item.Name)")

        if ($item.PSIsContainer) {
            $passo = if ($ultimo) { $cEspaco } else { $cBarra }
            Walk-Arvore -Dir $item.FullName -Prefixo ($Prefixo + $passo) -Nivel ($Nivel + 1)
        }
    }
}

$raizResolvida = (Resolve-Path -LiteralPath $Raiz).Path
$script:linhas = [System.Collections.Generic.List[string]]::new()
$script:linhas.Add((Split-Path -Leaf $raizResolvida))
Walk-Arvore -Dir $raizResolvida -Prefixo "" -Nivel 1

$destino = Join-Path $raizResolvida "arvore_projeto.txt"
[System.IO.File]::WriteAllLines($destino, $script:linhas, $utf8Bom)
$script:linhas | ForEach-Object { Write-Output $_ }