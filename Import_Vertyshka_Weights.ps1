[CmdletBinding()]
param(
    [ValidateSet('POCKET', 'FULL', '100M')]
    [string]$Mode,

    [string[]]$SearchRoot = @(),

    [switch]$MoveSource,

    [long]$MinimumSizeBytes = 1048576
)

$ErrorActionPreference = 'Stop'
$targetDirectory = (Get-Item -LiteralPath $PSScriptRoot).FullName

if (-not $Mode) {
    $modeFile = Join-Path $targetDirectory 'vertyshka-build-mode.txt'
    if (Test-Path -LiteralPath $modeFile) {
        $Mode = (Get-Content -LiteralPath $modeFile -Raw).Trim().ToUpperInvariant()
    }
    if ($Mode -notin @('POCKET', 'FULL', '100M')) {
        $Mode = '100M'
    }
}

$rules = switch ($Mode) {
    '100M' {
        @(
            [pscustomobject]@{ FileName = 'brain_v7_100m.bin'; DestinationName = 'brain_v7_100m.bin' },
            [pscustomobject]@{ FileName = 'brain_v7_100m.bin.best.bin'; DestinationName = 'brain_v7_100m.bin' },
            [pscustomobject]@{ FileName = 'brain_v6_full.bin'; DestinationName = 'brain_v6_full.bin' },
            [pscustomobject]@{ FileName = 'brain_v6_full.bin.best.bin'; DestinationName = 'brain_v6_full.bin' }
        )
    }
    'FULL' {
        @(
            [pscustomobject]@{ FileName = 'brain_v6_full.bin'; DestinationName = 'brain_v6_full.bin' },
            [pscustomobject]@{ FileName = 'brain_v6_full.bin.best.bin'; DestinationName = 'brain_v6_full.bin' }
        )
    }
    'POCKET' {
        @(
            [pscustomobject]@{ FileName = 'brain_v6.bin'; DestinationName = 'brain_v6.bin' },
            [pscustomobject]@{ FileName = 'brain_v6.bin.best.bin'; DestinationName = 'brain_v6.bin' }
        )
    }
}

# An exact target checkpoint always wins. For 100M, an existing FULL 50M
# checkpoint is also sufficient because the GUI performs the warm-start.
$targetNames = @($rules | Select-Object -ExpandProperty DestinationName -Unique)
foreach ($name in $targetNames) {
    $alreadyThere = Join-Path $targetDirectory $name
    if (Test-Path -LiteralPath $alreadyThere -PathType Leaf) {
        Write-Host "Веса уже находятся в папке приложения: $alreadyThere" -ForegroundColor Green
        return
    }
}

$roots = [System.Collections.Generic.List[string]]::new()
function Add-SearchRoot {
    param([string]$Path)

    if ([string]::IsNullOrWhiteSpace($Path)) { return }
    try {
        if (-not (Test-Path -LiteralPath $Path -PathType Container)) { return }
        $fullPath = (Get-Item -LiteralPath $Path).FullName
        foreach ($existing in $script:roots) {
            if ([string]::Equals($existing, $fullPath, [System.StringComparison]::OrdinalIgnoreCase)) {
                return
            }
        }
        $script:roots.Add($fullPath)
    } catch {
        Write-Verbose "Пропускаю недоступную папку поиска: $Path"
    }
}

Add-SearchRoot $targetDirectory
$parentDirectory = Split-Path -Parent $targetDirectory
if ($parentDirectory) { Add-SearchRoot $parentDirectory }

if ($env:USERPROFILE) {
    Add-SearchRoot (Join-Path $env:USERPROFILE 'Downloads')
    Add-SearchRoot (Join-Path $env:USERPROFILE 'Desktop')
    Add-SearchRoot (Join-Path $env:USERPROFILE 'Documents')
}
if ($env:VERTYSHKA_WEIGHTS_DIR) {
    foreach ($path in ($env:VERTYSHKA_WEIGHTS_DIR -split ';')) {
        Add-SearchRoot $path
    }
}
foreach ($path in $SearchRoot) {
    Add-SearchRoot $path
}

$selected = $null
foreach ($rule in $rules) {
    foreach ($root in $roots) {
        $directPath = Join-Path $root $rule.FileName
        if (Test-Path -LiteralPath $directPath -PathType Leaf) {
            $candidate = Get-Item -LiteralPath $directPath
            if ($candidate.Length -ge $MinimumSizeBytes) {
                $selected = [pscustomobject]@{
                    File = $candidate
                    DestinationName = $rule.DestinationName
                }
                break
            }
        }

        $matches = @(
            Get-ChildItem -LiteralPath $root -Filter $rule.FileName -File -Recurse -Depth 6 -ErrorAction SilentlyContinue |
                Where-Object { $_.Length -ge $MinimumSizeBytes } |
                Sort-Object @{ Expression = { $_.FullName.Length } }, @{ Expression = { $_.LastWriteTimeUtc }; Descending = $true }
        )
        if ($matches.Count -gt 0) {
            $selected = [pscustomobject]@{
                File = $matches[0]
                DestinationName = $rule.DestinationName
            }
            break
        }
    }
    if ($selected) { break }
}

if (-not $selected) {
    $expected = if ($Mode -eq '100M') {
        'brain_v7_100m.bin или совместимый brain_v6_full.bin'
    } elseif ($Mode -eq 'FULL') {
        'brain_v6_full.bin'
    } else {
        'brain_v6.bin'
    }
    Write-Warning "Checkpoint не найден. Ожидается $expected. Папки поиска: $($roots -join '; ')"
    Write-Host 'Можно указать дополнительную папку через VERTYSHKA_WEIGHTS_DIR или параметр -SearchRoot.' -ForegroundColor Yellow
    return
}

$sourcePath = $selected.File.FullName
$destinationPath = Join-Path $targetDirectory $selected.DestinationName
if (Test-Path -LiteralPath $destinationPath) {
    Write-Host "Файл назначения уже существует, не перезаписываю: $destinationPath" -ForegroundColor Yellow
    return
}

$tempPath = "$destinationPath.importing-$PID"
try {
    Write-Host "Найдены веса: $sourcePath" -ForegroundColor Cyan
    Write-Host "Копирую в:    $destinationPath" -ForegroundColor Cyan
    Copy-Item -LiteralPath $sourcePath -Destination $tempPath -ErrorAction Stop

    $copied = Get-Item -LiteralPath $tempPath
    if ($copied.Length -ne $selected.File.Length -or $copied.Length -lt $MinimumSizeBytes) {
        throw "Проверка размера копии не пройдена: исходный файл $($selected.File.Length) байт, копия $($copied.Length) байт."
    }

    # File.Move without overwrite is atomic on the same volume and protects an
    # existing checkpoint from accidental replacement.
    [System.IO.File]::Move($tempPath, $destinationPath)

    if ($MoveSource) {
        Remove-Item -LiteralPath $sourcePath -Force
        Write-Host 'Исходный файл удалён после успешной проверки копии (-MoveSource).' -ForegroundColor Yellow
    } else {
        Write-Host 'Оригинал оставлен на месте; импорт завершён.' -ForegroundColor Green
    }

    Write-Host "Импортировано: $destinationPath ($((Get-Item -LiteralPath $destinationPath).Length.ToString('N0')) байт)." -ForegroundColor Green
} catch {
    Remove-Item -LiteralPath $tempPath -Force -ErrorAction SilentlyContinue
    throw "Не удалось безопасно импортировать checkpoint: $($_.Exception.Message)"
}
