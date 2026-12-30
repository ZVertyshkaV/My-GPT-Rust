param(
    [switch]$Full
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$source = Join-Path $PSScriptRoot 'gpt_v3_cuda.rs'
$output = Join-Path $PSScriptRoot 'gpt_cuda.exe'

if (-not (Get-Command rustc -ErrorAction SilentlyContinue)) {
    throw 'rustc не найден. Установи Rust stable x86_64-pc-windows-msvc и открой PowerShell заново.'
}
foreach ($f in @($source)) {
    if (-not (Test-Path -LiteralPath $f)) { throw "Не найден файл: $f" }
}

# Ищем установленный CUDA Toolkit. nvidia-smi сам по себе не означает, что cuBLAS установлен.
$binCandidates = [System.Collections.Generic.List[string]]::new()
if ($env:CUDA_PATH) {
    $binCandidates.Add((Join-Path $env:CUDA_PATH 'bin\x64'))
    $binCandidates.Add((Join-Path $env:CUDA_PATH 'bin'))
}
$toolkitRoot = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
if (Test-Path $toolkitRoot) {
    Get-ChildItem -LiteralPath $toolkitRoot -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending |
        ForEach-Object {
            $binCandidates.Add((Join-Path $_.FullName 'bin\x64'))
            $binCandidates.Add((Join-Path $_.FullName 'bin'))
        }
}
foreach ($p in ($env:PATH -split ';')) {
    if ($p -and (Test-Path -LiteralPath $p)) { $binCandidates.Add($p) }
}

$versionPairs = @(
    @{ Runtime = 'cudart64_13.dll'; Blas = 'cublas64_13.dll'; Name = 'CUDA 13' },
    @{ Runtime = 'cudart64_12.dll'; Blas = 'cublas64_12.dll'; Name = 'CUDA 12' },
    @{ Runtime = 'cudart64_110.dll'; Blas = 'cublas64_11.dll'; Name = 'CUDA 11' },
    @{ Runtime = 'cudart64_102.dll'; Blas = 'cublas64_10.dll'; Name = 'CUDA 10.2' },
    @{ Runtime = 'cudart64_101.dll'; Blas = 'cublas64_10.dll'; Name = 'CUDA 10.1' }
)
$selectedBin = $null
$selectedVersion = $null
foreach ($bin in ($binCandidates | Select-Object -Unique)) {
    foreach ($pair in $versionPairs) {
        if ((Test-Path (Join-Path $bin $pair.Runtime)) -and (Test-Path (Join-Path $bin $pair.Blas))) {
            $selectedBin = $bin
            $selectedVersion = $pair.Name
            break
        }
    }
    if ($selectedBin) { break }
}
if (-not $selectedBin) {
    throw 'Не найдены cudart64_*.dll и cublas64_*.dll. Установи NVIDIA CUDA Toolkit (с компонентом cuBLAS), затем открой новое PowerShell.'
}


# Native kernels are required for the strict CUDA desktop runtime.
$nvccCandidates = [System.Collections.Generic.List[string]]::new()
if ($env:CUDA_PATH) {
    $nvccCandidates.Add((Join-Path $env:CUDA_PATH 'bin\nvcc.exe'))
}
if (Test-Path $toolkitRoot) {
    Get-ChildItem -LiteralPath $toolkitRoot -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending |
        ForEach-Object { $nvccCandidates.Add((Join-Path $_.FullName 'bin\nvcc.exe')) }
}
$nvccCommand = Get-Command nvcc.exe -ErrorAction SilentlyContinue
if ($nvccCommand) { $nvccCandidates.Add($nvccCommand.Source) }
$nvcc = $nvccCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $nvcc) {
    throw 'nvcc.exe не найден. Установи CUDA Toolkit с компонентом nvcc; без native CUDA kernels строгий GPU-режим не запускается.'
}
$kernelSource = Join-Path $PSScriptRoot 'cuda_kernels.cu'
$kernelOutput = Join-Path $PSScriptRoot 'vert_cuda_kernels.dll'
if (-not (Test-Path -LiteralPath $kernelSource)) { throw "Не найден файл CUDA-ядер: $kernelSource" }
# nvcc on Windows requires the MSVC compiler and its INCLUDE/LIB environment.
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) {
        throw 'cl.exe не найден. Установи Visual Studio 2022 Build Tools с компонентом Desktop development with C++.'
    }
    $vsInstall = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -ne 0 -or -not $vsInstall) {
        throw 'Не найден установленный MSVC C++ x64 toolset для nvcc.'
    }
    $vsDevCmd = Join-Path $vsInstall 'Common7\Tools\VsDevCmd.bat'
    if (-not (Test-Path -LiteralPath $vsDevCmd)) {
        throw "Не найден VsDevCmd.bat: $vsDevCmd"
    }
    $setupCommand = 'call "' + $vsDevCmd + '" -no_logo -arch=x64 -host_arch=x64 && set'
    $environmentLines = & (Join-Path $env:WINDIR 'System32\cmd.exe') /d /s /c $setupCommand
    if ($LASTEXITCODE -ne 0) {
        throw 'Не удалось инициализировать MSVC Developer Environment через VsDevCmd.bat.'
    }
    foreach ($line in $environmentLines) {
        $separator = $line.IndexOf('=')
        if ($separator -le 0) { continue }
        $name = $line.Substring(0, $separator)
        if ($name -notmatch '^[A-Za-z_][A-Za-z0-9_]*$') { continue }
        [Environment]::SetEnvironmentVariable($name, $line.Substring($separator + 1), 'Process')
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        throw 'VsDevCmd.bat выполнен, но cl.exe не появился в PATH.'
    }
}
Write-Host "MSVC compiler: $((Get-Command cl.exe).Source)" -ForegroundColor Cyan

$cudaArch = $env:VERTYSHKA_CUDA_ARCH
if (-not $cudaArch) { $cudaArch = 'sm_75' }
if ($cudaArch -notmatch '^sm_[0-9]{2,3}$') {
    throw "Неверный VERTYSHKA_CUDA_ARCH: '$cudaArch'. Ожидается, например, sm_75."
}
& nvcc -O3 -std=c++14 "-arch=$cudaArch" --shared -cudart static -Xcompiler '/MD' $kernelSource -o $kernelOutput
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $kernelOutput) -or (Get-Item -LiteralPath $kernelOutput).Length -eq 0) {
    throw 'Не удалось собрать vert_cuda_kernels.dll.'
}
Write-Host "Native CUDA kernels готовы: $kernelOutput" -ForegroundColor Green

# DLL CUDA и их зависимости должны быть доступны и при запуске gpt_cuda.exe.
$env:PATH = "$selectedBin;$env:PATH"
Remove-Item Env:CPU -ErrorAction SilentlyContinue

Write-Host "Rust: $(& rustc --version)" -ForegroundColor Cyan
Write-Host "Найден ${selectedVersion}: $selectedBin" -ForegroundColor Cyan
$rustArgs = @('-O', '--edition', '2021', '-C', 'target-cpu=native', '--cfg', 'cuda')
if ($Full) {
    $rustArgs += @('--cfg', 'full')
    Write-Host 'Режим FULL: включены локальные окна и Gated Attention; экспорт GGUF отключён.' -ForegroundColor Yellow
} else {
    Write-Host 'Режим POCKET: совместимая базовая архитектура; доступен экспорт GGUF.' -ForegroundColor Cyan
}
Write-Host 'Собираю CUDA/cuBLAS-версию...' -ForegroundColor Cyan
& rustc @rustArgs $source -o $output
if ($LASTEXITCODE -ne 0) {
    throw "Сборка завершилась с кодом $LASTEXITCODE. Выше находится ошибка rustc."
}
Write-Host "Готово: $output" -ForegroundColor Green
Write-Host 'Запуск: .\gpt_cuda.exe' -ForegroundColor Green
) {
    throw 'VERTYSHKA_CUDA_ARCH должен иметь формат sm_75.'
}
Write-Host "Собираю native CUDA kernels ($cudaArch): $kernelOutput" -ForegroundColor Cyan
& $nvcc -O3 -std=c++14 "-arch=$cudaArch" --shared -cudart static -Xcompiler '/MD' $kernelSource -o $kernelOutput
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $kernelOutput) -or (Get-Item -LiteralPath $kernelOutput).Length -eq 0) {
    throw 'Не удалось собрать vert_cuda_kernels.dll.'
}
Write-Host "Native CUDA kernels готовы: $kernelOutput" -ForegroundColor Green

# DLL CUDA и их зависимости должны быть доступны и при запуске gpt_cuda.exe.
$env:PATH = "$selectedBin;$env:PATH"
Remove-Item Env:CPU -ErrorAction SilentlyContinue

Write-Host "Rust: $(& rustc --version)" -ForegroundColor Cyan
Write-Host "Найден ${selectedVersion}: $selectedBin" -ForegroundColor Cyan
$rustArgs = @('-O', '--edition', '2021', '-C', 'target-cpu=native', '--cfg', 'cuda')
if ($Full) {
    $rustArgs += @('--cfg', 'full')
    Write-Host 'Режим FULL: включены локальные окна и Gated Attention; экспорт GGUF отключён.' -ForegroundColor Yellow
} else {
    Write-Host 'Режим POCKET: совместимая базовая архитектура; доступен экспорт GGUF.' -ForegroundColor Cyan
}
Write-Host 'Собираю CUDA/cuBLAS-версию...' -ForegroundColor Cyan
& rustc @rustArgs $source -o $output
if ($LASTEXITCODE -ne 0) {
    throw "Сборка завершилась с кодом $LASTEXITCODE. Выше находится ошибка rustc."
}
Write-Host "Готово: $output" -ForegroundColor Green
Write-Host 'Запуск: .\gpt_cuda.exe' -ForegroundColor Green
