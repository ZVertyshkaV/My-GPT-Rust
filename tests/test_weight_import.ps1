$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$importScript = Join-Path $repoRoot 'Import_Vertyshka_Weights.ps1'
if (-not (Test-Path -LiteralPath $importScript)) {
    throw "Checkpoint importer is missing: $importScript"
}

$testRoot = Join-Path ([System.IO.Path]::GetTempPath()) "VertyshkaAI-weights-test-$PID"
try {
    $app = Join-Path $testRoot 'app'
    $weights = Join-Path $testRoot 'weights'
    New-Item -ItemType Directory -Force -Path $app, $weights | Out-Null
    Copy-Item -LiteralPath $importScript -Destination $app

    $source = Join-Path $weights 'brain_v7_100m.bin'
    $payload = [byte[]]::new(1048576 + 37)
    [System.IO.File]::WriteAllBytes($source, $payload)

    & (Join-Path $app 'Import_Vertyshka_Weights.ps1') -Mode 100M -SearchRoot $weights

    $destination = Join-Path $app 'brain_v7_100m.bin'
    if (-not (Test-Path -LiteralPath $destination -PathType Leaf)) {
        throw '100M checkpoint was not copied into the application directory.'
    }
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw 'The source checkpoint was removed even though -MoveSource was not specified.'
    }
    if ((Get-Item -LiteralPath $destination).Length -ne $payload.Length) {
        throw 'The imported checkpoint size does not match the source.'
    }

    $app2 = Join-Path $testRoot 'app-move'
    $weights2 = Join-Path $testRoot 'weights-move'
    New-Item -ItemType Directory -Force -Path $app2, $weights2 | Out-Null
    Copy-Item -LiteralPath $importScript -Destination $app2
    $source2 = Join-Path $weights2 'brain_v6.bin'
    [System.IO.File]::WriteAllBytes($source2, $payload)

    & (Join-Path $app2 'Import_Vertyshka_Weights.ps1') -Mode POCKET -SearchRoot $weights2 -MoveSource

    $destination2 = Join-Path $app2 'brain_v6.bin'
    if (-not (Test-Path -LiteralPath $destination2 -PathType Leaf)) {
        throw 'POCKET checkpoint was not imported with -MoveSource.'
    }
    if (Test-Path -LiteralPath $source2) {
        throw 'Source checkpoint was not removed after a verified -MoveSource import.'
    }

    $app3 = Join-Path $testRoot 'app-no-overwrite'
    $weights3 = Join-Path $testRoot 'weights-no-overwrite'
    New-Item -ItemType Directory -Force -Path $app3, $weights3 | Out-Null
    Copy-Item -LiteralPath $importScript -Destination $app3
    $protected = Join-Path $app3 'brain_v7_100m.bin'
    [System.IO.File]::WriteAllText($protected, 'keep-existing-checkpoint')
    $source3 = Join-Path $weights3 'brain_v7_100m.bin'
    [System.IO.File]::WriteAllBytes($source3, $payload)

    & (Join-Path $app3 'Import_Vertyshka_Weights.ps1') -Mode 100M -SearchRoot $weights3

    if ((Get-Content -LiteralPath $protected -Raw) -ne 'keep-existing-checkpoint') {
        throw 'Importer overwrote an existing checkpoint.'
    }

    Write-Host 'Checkpoint importer tests passed.' -ForegroundColor Green
} finally {
    Remove-Item -LiteralPath $testRoot -Recurse -Force -ErrorAction SilentlyContinue
}
