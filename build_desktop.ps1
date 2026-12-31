param(
    [switch]$Full,
    [switch]$Model100M,
    [switch]$Pocket,
    [switch]$NoLaunch
)

if ($Pocket -and ($Full -or $Model100M)) {
    throw 'Выбери только один профиль: -Pocket, -Full (50M) или -Model100M.'
}
if (-not $Full -and -not $Model100M -and -not $Pocket) {
    $Model100M = $true
}
if ($Model100M) { $Full = $true }

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

Write-Host 'Шаг 1/2: собираю модель CUDA/cuBLAS...' -ForegroundColor Cyan
$buildArgs = @{}
if ($Full) { $buildArgs.Full = $true }
if ($Model100M) { $buildArgs.Model100M = $true }
if ($Pocket) { $buildArgs.Pocket = $true }
& (Join-Path $PSScriptRoot 'build_cuda.ps1') @buildArgs
if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $PSScriptRoot 'gpt_cuda.exe'))) {
    throw 'Не удалось собрать gpt_cuda.exe. Исправь ошибку CUDA/Rust выше.'
}
$kernelDll = Join-Path $PSScriptRoot 'vert_cuda_kernels.dll'
if (-not (Test-Path -LiteralPath $kernelDll) -or (Get-Item -LiteralPath $kernelDll).Length -eq 0) {
    throw 'Не собрана vert_cuda_kernels.dll. Native CUDA kernels обязательны для Windows FULL/POCKET.'
}

Write-Host 'Шаг 2/2: ищу компилятор C# для графического приложения...' -ForegroundColor Cyan
$candidates = @(
    (Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'),
    (Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe')
)
$csc = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $csc) {
    $compilerCommand = Get-Command csc.exe -ErrorAction SilentlyContinue
    if ($compilerCommand) { $csc = $compilerCommand.Source }
}
if (-not $csc) {
    $vsRoot = Join-Path $env:ProgramFiles 'Microsoft Visual Studio'
    if (Test-Path $vsRoot) {
        $csc = Get-ChildItem -LiteralPath $vsRoot -Filter csc.exe -File -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match 'Roslyn' } |
            Select-Object -First 1 -ExpandProperty FullName
    }
}
if (-not $csc) {
    throw 'Не найден csc.exe. Установи .NET Framework 4.8 Developer Pack или Visual Studio Build Tools с .NET desktop build tools, затем повтори сборку.'
}

$engineExe = Join-Path $PSScriptRoot 'gpt_cuda.exe'
$guiSource = Join-Path $PSScriptRoot 'GPT_Desktop.cs'
$guiExe = Join-Path $PSScriptRoot 'Vertyshka_AI.exe'
if (-not (Test-Path $guiSource)) { throw "Не найден $guiSource" }
$vocabResource = Join-Path $PSScriptRoot 'vocab_v5.txt'
$tokensResource = Join-Path $PSScriptRoot 'tokens_v5.txt'
$sftResource = Join-Path $PSScriptRoot 'sft.example.jsonl'
$updaterResource = Join-Path $PSScriptRoot 'Update_Vertyshka_AI.ps1'
$projectManagerResource = Join-Path $PSScriptRoot 'Project_Manager.ps1'
$buildInfoResource = Join-Path ([System.IO.Path]::GetTempPath()) ("VertyshkaBuildInfo-" + $PID.ToString() + ".txt")
$buildNumber = 0
if ($env:VERTYSHKA_BUILD_NUMBER -match '^\d+
    if (-not (Test-Path -LiteralPath $resourcePath -PathType Leaf)) {
        throw "Не найден встраиваемый ресурс: $resourcePath"
    }
}
& $csc /nologo /target:winexe /platform:x64 /codepage:65001 "/out:$guiExe" "/resource:$engineExe,VertyshkaEngine" "/resource:$kernelDll,VertyshkaCudaKernels" "/resource:$vocabResource,VertyshkaVocab" "/resource:$tokensResource,VertyshkaTokens" "/resource:$sftResource,VertyshkaSftExample" "/resource:$updaterResource,VertyshkaUpdater" "/resource:$projectManagerResource,VertyshkaProjectManager" "/resource:$buildInfoResource,VertyshkaBuildInfo" /reference:System.dll /reference:System.Core.dll /reference:System.Drawing.dll /reference:System.Windows.Forms.dll $guiSource
Remove-Item -LiteralPath $buildInfoResource -Force -ErrorAction SilentlyContinue
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $guiExe)) {
    throw 'Не удалось собрать Vertyshka_AI.exe. Проверь сообщение компилятора выше.'
}

# gpt_cuda.exe is a build intermediate; the Rust engine is embedded in the GUI.
Remove-Item -LiteralPath (Join-Path $PSScriptRoot 'gpt_cuda.exe') -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $kernelDll -Force -ErrorAction SilentlyContinue

$buildMode = if ($Model100M) { '100M' } elseif ($Full) { 'FULL' } else { 'POCKET' }
Set-Content -LiteralPath (Join-Path $PSScriptRoot 'vertyshka-build-mode.txt') -Value $buildMode -Encoding Ascii

Write-Host ''
Write-Host 'ГОТОВО!' -ForegroundColor Green
Write-Host "Приложение: $guiExe" -ForegroundColor Green
Write-Host "Rust/CUDA-движок и native CUDA kernels встроены внутрь Vertyshka_AI.exe." -ForegroundColor Green
if (-not $NoLaunch) {
    Write-Host 'Запускаю Vertyshka_AI.exe...' -ForegroundColor Green
    if ($Model100M) {
        Start-Process -FilePath $guiExe -WorkingDirectory $PSScriptRoot -ArgumentList '-100m'
    } elseif ($Full) {
        Start-Process -FilePath $guiExe -WorkingDirectory $PSScriptRoot -ArgumentList '-full'
    } else {
        Start-Process -FilePath $guiExe -WorkingDirectory $PSScriptRoot -ArgumentList '-pocket'
    }
}
) { $buildNumber = [int]$env:VERTYSHKA_BUILD_NUMBER }
elseif ($env:GITHUB_RUN_NUMBER -match '^\d+
    if (-not (Test-Path -LiteralPath $resourcePath -PathType Leaf)) {
        throw "Не найден встраиваемый ресурс: $resourcePath"
    }
}
& $csc /nologo /target:winexe /platform:x64 /codepage:65001 "/out:$guiExe" "/resource:$engineExe,VertyshkaEngine" "/resource:$kernelDll,VertyshkaCudaKernels" "/resource:$vocabResource,VertyshkaVocab" "/resource:$tokensResource,VertyshkaTokens" "/resource:$sftResource,VertyshkaSftExample" "/resource:$updaterResource,VertyshkaUpdater" "/resource:$projectManagerResource,VertyshkaProjectManager" /reference:System.dll /reference:System.Core.dll /reference:System.Drawing.dll /reference:System.Windows.Forms.dll $guiSource
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $guiExe)) {
    throw 'Не удалось собрать Vertyshka_AI.exe. Проверь сообщение компилятора выше.'
}

# gpt_cuda.exe is a build intermediate; the Rust engine is embedded in the GUI.
Remove-Item -LiteralPath (Join-Path $PSScriptRoot 'gpt_cuda.exe') -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $kernelDll -Force -ErrorAction SilentlyContinue

$buildMode = if ($Model100M) { '100M' } elseif ($Full) { 'FULL' } else { 'POCKET' }
Set-Content -LiteralPath (Join-Path $PSScriptRoot 'vertyshka-build-mode.txt') -Value $buildMode -Encoding Ascii

Write-Host ''
Write-Host 'ГОТОВО!' -ForegroundColor Green
Write-Host "Приложение: $guiExe" -ForegroundColor Green
Write-Host "Rust/CUDA-движок и native CUDA kernels встроены внутрь Vertyshka_AI.exe." -ForegroundColor Green
if (-not $NoLaunch) {
    Write-Host 'Запускаю Vertyshka_AI.exe...' -ForegroundColor Green
    if ($Model100M) {
        Start-Process -FilePath $guiExe -WorkingDirectory $PSScriptRoot -ArgumentList '-100m'
    } elseif ($Full) {
        Start-Process -FilePath $guiExe -WorkingDirectory $PSScriptRoot -ArgumentList '-full'
    } else {
        Start-Process -FilePath $guiExe -WorkingDirectory $PSScriptRoot -ArgumentList '-pocket'
    }
}
) { $buildNumber = [int]$env:GITHUB_RUN_NUMBER }
$commitId = 'local'
$gitCommand = Get-Command git -ErrorAction SilentlyContinue
if ($gitCommand) {
    $candidateCommit = & $gitCommand.Source -C $PSScriptRoot rev-parse HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and $candidateCommit) { $commitId = $candidateCommit.Trim() }
}
Set-Content -LiteralPath $buildInfoResource -Value @("run=$buildNumber", "sha=$commitId") -Encoding Ascii
foreach ($resourcePath in @($vocabResource, $tokensResource, $sftResource, $updaterResource, $projectManagerResource, $buildInfoResource)) {
    if (-not (Test-Path -LiteralPath $resourcePath -PathType Leaf)) {
        throw "Не найден встраиваемый ресурс: $resourcePath"
    }
}
& $csc /nologo /target:winexe /platform:x64 /codepage:65001 "/out:$guiExe" "/resource:$engineExe,VertyshkaEngine" "/resource:$kernelDll,VertyshkaCudaKernels" "/resource:$vocabResource,VertyshkaVocab" "/resource:$tokensResource,VertyshkaTokens" "/resource:$sftResource,VertyshkaSftExample" "/resource:$updaterResource,VertyshkaUpdater" "/resource:$projectManagerResource,VertyshkaProjectManager" /reference:System.dll /reference:System.Core.dll /reference:System.Drawing.dll /reference:System.Windows.Forms.dll $guiSource
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $guiExe)) {
    throw 'Не удалось собрать Vertyshka_AI.exe. Проверь сообщение компилятора выше.'
}

# gpt_cuda.exe is a build intermediate; the Rust engine is embedded in the GUI.
Remove-Item -LiteralPath (Join-Path $PSScriptRoot 'gpt_cuda.exe') -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $kernelDll -Force -ErrorAction SilentlyContinue

$buildMode = if ($Model100M) { '100M' } elseif ($Full) { 'FULL' } else { 'POCKET' }
Set-Content -LiteralPath (Join-Path $PSScriptRoot 'vertyshka-build-mode.txt') -Value $buildMode -Encoding Ascii

Write-Host ''
Write-Host 'ГОТОВО!' -ForegroundColor Green
Write-Host "Приложение: $guiExe" -ForegroundColor Green
Write-Host "Rust/CUDA-движок и native CUDA kernels встроены внутрь Vertyshka_AI.exe." -ForegroundColor Green
if (-not $NoLaunch) {
    Write-Host 'Запускаю Vertyshka_AI.exe...' -ForegroundColor Green
    if ($Model100M) {
        Start-Process -FilePath $guiExe -WorkingDirectory $PSScriptRoot -ArgumentList '-100m'
    } elseif ($Full) {
        Start-Process -FilePath $guiExe -WorkingDirectory $PSScriptRoot -ArgumentList '-full'
    } else {
        Start-Process -FilePath $guiExe -WorkingDirectory $PSScriptRoot -ArgumentList '-pocket'
    }
}
