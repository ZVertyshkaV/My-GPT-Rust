param(
    [switch]$Full,
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$exe = Join-Path $PSScriptRoot 'Vertyshka_AI.exe'
$engineExe = Join-Path $PSScriptRoot 'gpt_cuda.exe'
$build = Join-Path $PSScriptRoot 'build_desktop.ps1'
$modeFile = Join-Path $PSScriptRoot 'vertyshka-build-mode.txt'
$requestedMode = if ($Full) { 'FULL' } else { 'POCKET' }

# Добавляем CUDA Runtime/cuBLAS в PATH также при запуске готового пакета без пересборки.
$cudaPairs = @(
    @{ Runtime = 'cudart64_13.dll'; Blas = 'cublas64_13.dll' },
    @{ Runtime = 'cudart64_12.dll'; Blas = 'cublas64_12.dll' },
    @{ Runtime = 'cudart64_110.dll'; Blas = 'cublas64_11.dll' },
    @{ Runtime = 'cudart64_102.dll'; Blas = 'cublas64_10.dll' },
    @{ Runtime = 'cudart64_101.dll'; Blas = 'cublas64_10.dll' }
)
$cudaBins = [System.Collections.Generic.List[string]]::new()
if ($env:CUDA_PATH) {
    $cudaBins.Add((Join-Path $env:CUDA_PATH 'bin'))
    $cudaBins.Add((Join-Path $env:CUDA_PATH 'bin\x64'))
}
$cudaRoot = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
if (Test-Path -LiteralPath $cudaRoot) {
    Get-ChildItem -LiteralPath $cudaRoot -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending |
        ForEach-Object {
            $cudaBins.Add((Join-Path $_.FullName 'bin'))
            $cudaBins.Add((Join-Path $_.FullName 'bin\x64'))
        }
}
foreach ($candidate in ($cudaBins | Select-Object -Unique)) {
    foreach ($pair in $cudaPairs) {
        if ((Test-Path -LiteralPath (Join-Path $candidate $pair.Runtime)) -and
            (Test-Path -LiteralPath (Join-Path $candidate $pair.Blas))) {
            $env:PATH = "$candidate;$env:PATH"
            break
        }
    }
    if ($cudaPairs | Where-Object {
        (Test-Path -LiteralPath (Join-Path $candidate $_.Runtime)) -and
        (Test-Path -LiteralPath (Join-Path $candidate $_.Blas))
    } | Select-Object -First 1) { break }
}
$cudaReady = $false
foreach ($candidate in ($env:PATH -split ';')) {
    if (-not $candidate) { continue }
    foreach ($pair in $cudaPairs) {
        if ((Test-Path -LiteralPath (Join-Path $candidate $pair.Runtime)) -and
            (Test-Path -LiteralPath (Join-Path $candidate $pair.Blas))) {
            $cudaReady = $true
            break
        }
    }
    if ($cudaReady) { break }
}
if (-not $cudaReady) {
    throw 'Не найдены совместимые CUDA Runtime/cuBLAS DLL. Установи CUDA Toolkit с компонентом cuBLAS или добавь его bin в PATH.'
}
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
