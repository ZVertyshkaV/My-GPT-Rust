param(
    [switch]$Full,
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$exe = Join-Path $PSScriptRoot 'Vertyshka_AI.exe'
$build = Join-Path $PSScriptRoot 'build_desktop.ps1'

# FULL требует соответствующей пересборки Rust-движка, поэтому собираем явно.
$mustBuild = $Rebuild -or $Full -or -not (Test-Path -LiteralPath $exe)
if ($mustBuild) {
    if (-not (Test-Path -LiteralPath $build)) {
        throw "Не найден PowerShell-скрипт сборки: $build"
    }

    $buildArgs = @{ NoLaunch = $true }
    if ($Full) { $buildArgs.Full = $true }

    Write-Host 'Собираю Vertyshka_AI через PowerShell...' -ForegroundColor Cyan
    & $build @buildArgs

    if (-not (Test-Path -LiteralPath $exe)) {
        throw 'Сборка не создала Vertyshka_AI.exe. Проверь сообщения rustc и C# компилятора выше.'
    }
}

if (-not (Test-Path -LiteralPath $exe)) {
    throw "Не найден исполняемый файл: $exe"
}

$startArgs = @()
if ($Full) { $startArgs += '-full' }

Write-Host "Запускаю $exe" -ForegroundColor Green
Start-Process -FilePath $exe -WorkingDirectory $PSScriptRoot -ArgumentList $startArgs
