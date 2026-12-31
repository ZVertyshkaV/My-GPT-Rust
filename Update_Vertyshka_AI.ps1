[CmdletBinding()]
param(
    [string]$InstallDirectory = $PSScriptRoot,
    [int]$AppPid = 0,
    [ValidateSet('POCKET', 'FULL', '100M')]
    [string]$Mode = '100M'
)

$ErrorActionPreference = 'Stop'
$repository = 'ZVertyshkaV/My-GPT-Rust'
$assetName = "Vertyshka_AI-Windows-x64-$Mode.zip"
$installRoot = (Resolve-Path -LiteralPath $InstallDirectory).Path
$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("VertyshkaUpdate-" + [guid]::NewGuid().ToString('N'))
$archivePath = Join-Path $tempRoot $assetName
$extractRoot = Join-Path $tempRoot 'package'
$backupRoot = Join-Path $installRoot ('.update-backup-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))

$replaceFiles = @(
    'Vertyshka_AI.exe',
    'Start_Vertyshka_AI.ps1',
    'Import_Vertyshka_Weights.ps1',
    'vertyshka-build-mode.txt',
    'README_DESKTOP_RU.txt'
)

try {
    New-Item -ItemType Directory -Force -Path $tempRoot, $extractRoot | Out-Null
    Write-Host 'Проверяю последнюю стабильную сборку GitHub...' -ForegroundColor Cyan
    $headers = @{ 'User-Agent' = 'Vertyshka_AI-Updater'; 'Accept' = 'application/vnd.github+json' }
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repository/releases/latest" -Headers $headers -TimeoutSec 30
    if (-not $release -or -not $release.assets) {
        throw 'GitHub пока не опубликовал стабильный релиз. Повтори проверку после завершения сборки.'
    }

    $asset = @($release.assets | Where-Object { $_.name -eq $assetName }) | Select-Object -First 1
    if (-not $asset) {
        throw "В последнем релизе $($release.tag_name) нет пакета $assetName."
    }

    Write-Host "Доступно обновление: $($release.name) [$Mode]" -ForegroundColor Green
    Write-Host "Загружаю $assetName..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $archivePath -Headers @{ 'User-Agent' = 'Vertyshka_AI-Updater' } -UseBasicParsing -TimeoutSec 180

    if (-not (Test-Path -LiteralPath $archivePath) -or (Get-Item -LiteralPath $archivePath).Length -lt 100000) {
        throw 'Скачанный ZIP пустой или подозрительно маленький.'
    }
    if (-not $asset.digest -or -not $asset.digest.StartsWith('sha256:')) {
        throw 'GitHub Release не предоставил SHA-256 для архива. Отказываюсь устанавливать непроверенный файл.'
    }
    $expectedHash = $asset.digest.Substring(7).ToLowerInvariant()
    $actualHash = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $expectedHash) {
        throw 'SHA-256 скачанного архива не совпадает с GitHub Release. Установка отменена.'
    }

    Expand-Archive -LiteralPath $archivePath -DestinationPath $extractRoot -Force
    $newExe = Get-ChildItem -LiteralPath $extractRoot -Filter 'Vertyshka_AI.exe' -File -Recurse | Select-Object -First 1
    if (-not $newExe -or $newExe.Length -lt 262144) {
        throw 'В архиве отсутствует корректный Vertyshka_AI.exe.'
    }
    $newPackageRoot = $newExe.Directory.FullName
    $newModeFile = Join-Path $newPackageRoot 'vertyshka-build-mode.txt'
    if (-not (Test-Path -LiteralPath $newModeFile)) {
        throw 'В пакете отсутствует vertyshka-build-mode.txt; обновление отменено.'
    }
    $newMode = (Get-Content -LiteralPath $newModeFile -Raw).Trim().ToUpperInvariant()
    if ($newMode -ne $Mode) {
        throw "Профиль в архиве ($newMode) не совпадает с запрошенным ($Mode)."
    }
    foreach ($name in $replaceFiles) {
        if (-not (Test-Path -LiteralPath (Join-Path $newPackageRoot $name) -PathType Leaf)) {
            throw "В новом пакете отсутствует обязательный файл: $name"
        }
    }

    Write-Host 'Архив и SHA-256 проверены. Готовлю резервную копию файлов приложения...' -ForegroundColor Green
    New-Item -ItemType Directory -Force -Path $backupRoot | Out-Null
    foreach ($name in $replaceFiles) {
        $oldPath = Join-Path $installRoot $name
        if (Test-Path -LiteralPath $oldPath -PathType Leaf) {
            Copy-Item -LiteralPath $oldPath -Destination (Join-Path $backupRoot $name) -Force
        }
    }

    if ($AppPid -gt 0) {
        Write-Host 'Ожидаю завершения приложения и сохранения checkpoint...' -ForegroundColor Yellow
        while (Get-Process -Id $AppPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 1 }
    }

    try {
        foreach ($name in $replaceFiles) {
            $source = Join-Path $newPackageRoot $name
            $destination = Join-Path $installRoot $name
            $staged = "$destination.update-$PID"
            Copy-Item -LiteralPath $source -Destination $staged -Force
            if ((Get-Item -LiteralPath $staged).Length -ne (Get-Item -LiteralPath $source).Length) {
                throw "Проверка копии не пройдена: $name"
            }
            Move-Item -LiteralPath $staged -Destination $destination -Force
        }
    }
    catch {
        Write-Warning 'Обновление не завершилось. Восстанавливаю предыдущие файлы приложения...'
        foreach ($name in $replaceFiles) {
            $saved = Join-Path $backupRoot $name
            if (Test-Path -LiteralPath $saved -PathType Leaf) {
                Copy-Item -LiteralPath $saved -Destination (Join-Path $installRoot $name) -Force
            }
        }
        throw
    }

    Write-Host 'Обновление установлено. Checkpoint, корпуса, SFT и память не изменялись.' -ForegroundColor Green
    $exePath = Join-Path $installRoot 'Vertyshka_AI.exe'
    Start-Process -FilePath $exePath -WorkingDirectory $installRoot -ArgumentList '-100m'
    Write-Host "Готово: Vertyshka_AI FULL 100M. Резервная копия приложения: $backupRoot" -ForegroundColor Green
}
catch {
    Write-Error ("Обновление отменено: " + $_.Exception.Message)
    Write-Host 'Существующие веса и пользовательские данные оставлены на месте.' -ForegroundColor Yellow
    exit 1
}
finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
