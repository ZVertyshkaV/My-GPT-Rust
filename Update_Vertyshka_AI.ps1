[CmdletBinding()]
param(
    [string]$InstallDirectory = $PSScriptRoot,
    [int]$AppPid = 0,
    [int]$ExpectedBuild = 0,
    [ValidateSet('POCKET', 'FULL', '100M')]
    [string]$Mode = '100M'
)

$ErrorActionPreference = 'Stop'
$repository = 'ZVertyshkaV/My-GPT-Rust'
$assetName = 'Vertyshka_AI_Setup.exe'
$installRoot = (Resolve-Path -LiteralPath $InstallDirectory).Path
$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('VertyshkaUpdate-' + [guid]::NewGuid().ToString('N'))
$backupRoot = Join-Path $tempRoot 'backup'
$installerPath = Join-Path $tempRoot $assetName
$setupStarted = $false
$managedFiles = @(
    'Vertyshka_AI.exe',
    'Start_Vertyshka_AI.ps1',
    'Import_Vertyshka_Weights.ps1',
    'vertyshka-build-mode.txt',
    'README_DESKTOP_RU.txt'
)

function Show-UpdateError {
    param([string]$Message)
    try {
        Add-Type -AssemblyName System.Windows.Forms
        [void][System.Windows.Forms.MessageBox]::Show(
            $Message,
            'Обновление Vertyshka_AI',
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Error
        )
    }
    catch {
        $Message | Out-File -LiteralPath (Join-Path $env:TEMP 'Vertyshka_AI_Update_Error.txt') -Encoding UTF8
    }
}

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    New-Item -ItemType Directory -Force -Path $tempRoot, $backupRoot | Out-Null

    $headers = @{
        'User-Agent' = 'Vertyshka_AI-Updater'
        'Accept' = 'application/vnd.github+json'
    }

    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repository/releases/latest" -Headers $headers -TimeoutSec 30
    $tag = [regex]::Match([string]$release.tag_name, '^windows-build-(\d+)$')
    if (-not $tag.Success) {
        throw 'Последний релиз GitHub не содержит корректного номера Windows-сборки.'
    }

    $releaseBuild = [int]$tag.Groups[1].Value
    if ($ExpectedBuild -gt 0 -and $releaseBuild -ne $ExpectedBuild) {
        throw "Релиз изменился во время проверки (ожидался build $ExpectedBuild, сейчас build $releaseBuild). Нажми «Проверить обновления» ещё раз."
    }

    $asset = @($release.assets | Where-Object { $_.name -eq $assetName }) | Select-Object -First 1
    if (-not $asset) {
        throw "В релизе $($release.tag_name) нет установщика $assetName. Обновление не запускалось."
    }
    if (-not $asset.digest -or -not ([string]$asset.digest).StartsWith('sha256:')) {
        throw 'GitHub не предоставил SHA-256 установщика. Отказываюсь запускать непроверенный файл.'
    }

    Write-Host "Скачиваю установщик Vertyshka_AI build $releaseBuild..."
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $installerPath -Headers @{ 'User-Agent' = 'Vertyshka_AI-Updater' } -UseBasicParsing -TimeoutSec 600

    if (-not (Test-Path -LiteralPath $installerPath -PathType Leaf) -or (Get-Item -LiteralPath $installerPath).Length -lt 250000) {
        throw 'Скачанный установщик пустой или имеет подозрительно маленький размер.'
    }

    $expectedHash = ([string]$asset.digest).Substring(7).ToLowerInvariant()
    $actualHash = (Get-FileHash -LiteralPath $installerPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $expectedHash) {
        throw 'SHA-256 установщика не совпадает с GitHub Release. Установка отменена.'
    }

    if ($AppPid -gt 0) {
        Write-Host 'Ожидаю завершения приложения и сохранения checkpoint...'
        $deadline = (Get-Date).AddMinutes(6)
        while (Get-Process -Id $AppPid -ErrorAction SilentlyContinue) {
            if ((Get-Date) -ge $deadline) {
                throw 'Приложение не завершилось за 6 минут. Установщик не запускался; checkpoint и файлы оставлены без изменений.'
            }
            Start-Sleep -Seconds 1
        }
    }

    foreach ($name in $managedFiles) {
        $current = Join-Path $installRoot $name
        if (Test-Path -LiteralPath $current -PathType Leaf) {
            Copy-Item -LiteralPath $current -Destination (Join-Path $backupRoot $name) -Force
        }
    }

    Write-Host "Запускаю тихую установку build $releaseBuild в $installRoot..."
    $setupArguments = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /SP- /CLOSEAPPLICATIONS /DIR="' + $installRoot + '"'
    $setupStarted = $true
    $setup = Start-Process -FilePath $installerPath -ArgumentList $setupArguments -PassThru -Wait -WindowStyle Hidden

    if ($setup.ExitCode -ne 0) {
        throw "Установщик завершился с кодом $($setup.ExitCode)."
    }

    $installedExe = Join-Path $installRoot 'Vertyshka_AI.exe'
    if (-not (Test-Path -LiteralPath $installedExe -PathType Leaf) -or (Get-Item -LiteralPath $installedExe).Length -lt 250000) {
        throw 'После установки не найден корректный Vertyshka_AI.exe.'
    }

    Write-Host 'Установка завершена. Пользовательские данные не затрагивались.'
    Start-Process -FilePath $installedExe -WorkingDirectory $installRoot -ArgumentList '-100m'
}
catch {
    $message = 'Не удалось установить обновление Vertyshka_AI.' + [Environment]::NewLine + [Environment]::NewLine + $_.Exception.Message

    if ($setupStarted -and (Test-Path -LiteralPath $backupRoot)) {
        try {
            foreach ($name in $managedFiles) {
                $saved = Join-Path $backupRoot $name
                if (Test-Path -LiteralPath $saved -PathType Leaf) {
                    Copy-Item -LiteralPath $saved -Destination (Join-Path $installRoot $name) -Force
                }
            }
            $message += [Environment]::NewLine + [Environment]::NewLine + 'Предыдущие файлы приложения восстановлены.'
        }
        catch {
            $message += [Environment]::NewLine + [Environment]::NewLine + 'Автоматическое восстановление не удалось: ' + $_.Exception.Message
        }
    }

    Show-UpdateError -Message $message
    exit 1
}
finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
