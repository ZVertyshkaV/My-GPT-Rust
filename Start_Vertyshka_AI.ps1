param(
    [switch]$Full,
    [switch]$Model100M,
    [switch]$Pocket,
    [switch]$Rebuild
)

if ($Pocket -and ($Full -or $Model100M)) {
    throw 'Выбери только один профиль: -Pocket, -Full (50M) или -Model100M.'
}

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$exe = Join-Path $PSScriptRoot 'Vertyshka_AI.exe'
$build = Join-Path $PSScriptRoot 'build_desktop.ps1'
$modeFile = Join-Path $PSScriptRoot 'vertyshka-build-mode.txt'
$kernelDll = Join-Path $PSScriptRoot 'vert_cuda_kernels.dll'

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
$cudaFoundBin = $null
foreach ($candidate in ($cudaBins | Select-Object -Unique)) {
    foreach ($pair in $cudaPairs) {
        if ((Test-Path -LiteralPath (Join-Path $candidate $pair.Runtime)) -and
            (Test-Path -LiteralPath (Join-Path $candidate $pair.Blas))) {
            $cudaFoundBin = $candidate
            break
        }
    }
    if ($cudaFoundBin) { break }
}
if ($cudaFoundBin) {
    $env:PATH = "$cudaFoundBin;$env:PATH"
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
if ($Model100M) {
    $requestedMode = '100M'
} elseif ($Full) {
    $requestedMode = 'FULL'
} elseif ($Pocket) {
    $requestedMode = 'POCKET'
} elseif ($builtMode -in @('POCKET', 'FULL', '100M')) {
    # Respect an explicitly packaged artifact's mode.
    $requestedMode = $builtMode
} else {
    $requestedMode = '100M'
}

# Автоматически ищем checkpoint в папке приложения, рядом с ней и в обычных
# пользовательских папках. Исходный файл по умолчанию сохраняется.
$weightImporter = Join-Path $PSScriptRoot 'Import_Vertyshka_Weights.ps1'
if (Test-Path -LiteralPath $weightImporter) {
    $importArgs = @{ Mode = $requestedMode }
    if ($env:VERTYSHKA_WEIGHTS_DIR) {
        $importArgs.SearchRoot = @($env:VERTYSHKA_WEIGHTS_DIR -split ';')
    }
    Write-Host "Ищу веса модели для профиля $requestedMode..." -ForegroundColor Cyan
    & $weightImporter @importArgs
}

# Не запускаем GUI в одном режиме, когда Rust EXE был собран в другом.
$mustBuild = $Rebuild -or -not (Test-Path -LiteralPath $exe) -or
    -not (Test-Path -LiteralPath $kernelDll) -or $builtMode -ne $requestedMode
if ($mustBuild) {
    if (-not (Test-Path -LiteralPath $build)) {
        throw "Не найден PowerShell-скрипт сборки: $build"
    }

    $buildArgs = @{ NoLaunch = $true }
    if ($requestedMode -in @('FULL', '100M')) { $buildArgs.Full = $true }
    if ($requestedMode -eq '100M') { $buildArgs.Model100M = $true }
    if ($requestedMode -eq 'POCKET') { $buildArgs.Pocket = $true }

    Write-Host "Собираю Vertyshka_AI ($requestedMode) через PowerShell..." -ForegroundColor Cyan
    & $build @buildArgs

    if (-not (Test-Path -LiteralPath $exe)) {
        throw 'Сборка не завершилась успешно. Проверь сообщения rustc и C# компилятора выше.'
    }
    if (-not (Test-Path -LiteralPath $kernelDll)) {
        throw 'Сборка не создала vert_cuda_kernels.dll. Запуск без native CUDA kernels запрещён.'
    }
}
if (-not (Test-Path -LiteralPath $kernelDll)) {
    throw 'Рядом с приложением отсутствует vert_cuda_kernels.dll. Пересобери пакет с CUDA Toolkit.'
}

Write-Host "Запускаю $exe [$requestedMode]" -ForegroundColor Green
if ($requestedMode -eq '100M') {
    Start-Process -FilePath $exe -WorkingDirectory $PSScriptRoot -ArgumentList '-100m'
} elseif ($requestedMode -eq 'FULL') {
    Start-Process -FilePath $exe -WorkingDirectory $PSScriptRoot -ArgumentList '-full'
} else {
    Start-Process -FilePath $exe -WorkingDirectory $PSScriptRoot -ArgumentList '-pocket'
}
