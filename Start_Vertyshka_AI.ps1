param(
    [switch]$Full,
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$exe = Join-Path $PSScriptRoot 'Vertyshka_AI.exe'
$engineExe = Join-Path $PSScriptRoot 'gpt_cuda.exe'
$build = Join-Path $PSScriptRoot 'build_desktop.ps1'
$modeFile = Join-Path $PSScriptRoot '.vertyshka-build-mode'
$requestedMode = if ($Full) { 'FULL' } else { 'POCKET' }
$builtMode = ''
if (Test-Path -LiteralPath $modeFile) {
    $builtMode = (Get-Content -LiteralPath $modeFile -Raw).Trim().ToUpperInvariant()
}

# Не запускаем GUI в одном режиме, когда Rust EXE был собран в другом.
$mustBuild = $Rebuild -or -not (Test-Path -LiteralPath $exe) -or -not (Test-Path -LiteralPath $engineExe) -or $builtMode -ne $requestedMode
if ($mustBuild) {
    if (-not (Test-Path -LiteralPath $build)) {
        throw "Не найден PowerShell-скрипт сборки: $build"
    }

    $buildArgs = @{ NoLaunch = $true }
    if ($Full) { $buildArgs.Full = $true }

    Write-Host "Собираю Vertyshka_AI ($requestedMode) через PowerShell..." -ForegroundColor Cyan
    & $build @buildArgs

    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe)) {
        throw 'Сборка не завершилась успешно. Проверь сообщения rustc и C# компилятора выше.'
    }
}

$startArgs = @()
if ($Full) { $startArgs += '-full' }

Write-Host "Запускаю $exe [$requestedMode]" -ForegroundColor Green
if ($Full) {
    Start-Process -FilePath $exe -WorkingDirectory $PSScriptRoot -ArgumentList '-full'
} else {
    Start-Process -FilePath $exe -WorkingDirectory $PSScriptRoot
}
