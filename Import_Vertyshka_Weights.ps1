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

# Prefer the exact checkpoint for the selected profile. In 100M mode,
# still search for a native 100M file before accepting an existing 50M warm-start.
$preferredTargetName = $rules[0].DestinationName
$preferredTargetPath = Join-Path $targetDirectory $preferredTargetName
if (Test-Path -LiteralPath $preferredTargetPath -PathType Leaf) {
    Write-Host "Веса уже находятся в папке приложения: $preferredTargetPath" -ForegroundColor Green
    return
}
$fallbackCheckpointPath = $null
if ($Mode -eq '100M') {
    $fallbackCheckpointPath = Join-Path $targetDirectory 'brain_v6_full.bin'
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
if ($env:VERTYSHKA_WEIGHTS_DIR) {
    foreach ($path in ($env:VERTYSHKA_WEIGHTS_DIR -split ';')) {
        Add-SearchRoot $path
    }
}
foreach ($path in $SearchRoot) {
    Add-SearchRoot $path
}
$parentDirectory = Split-Path -Parent $targetDirectory
if ($parentDirectory) { Add-SearchRoot $parentDirectory }

if ($env:USERPROFILE) {
    Add-SearchRoot (Join-Path $env:USERPROFILE 'Downloads')
    Add-SearchRoot (Join-Path $env:USERPROFILE 'Desktop')
    Add-SearchRoot (Join-Path $env:USERPROFILE 'Documents')
}

function Get-ChildFilesWithinDepth {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Filter,
        [ValidateRange(0, 20)][int]$MaxDepth = 6
    )

    # Windows PowerShell 5.1 has no Get-ChildItem -Depth parameter.
    # Use a bounded breadth-first traversal and never follow junctions/symlinks.
    $queue = New-Object 'System.Collections.Generic.Queue[object]'
    $queue.Enqueue([pscustomobject]@{ Directory = $Path; Depth = 0 })
    $skipNames = @('.git', 'node_modules', 'target', 'WindowsApps', 'System Volume Information')

    while ($queue.Count -gt 0) {
        $entry = $queue.Dequeue()
        try {
            Get-ChildItem -LiteralPath $entry.Directory -Filter $Filter -File -ErrorAction SilentlyContinue
        } catch {
            continue
        }

        if ($entry.Depth -ge $MaxDepth) { continue }
        try {
            $children = Get-ChildItem -LiteralPath $entry.Directory -Directory -ErrorAction SilentlyContinue
            foreach ($child in $children) {
                if ($skipNames -contains $child.Name) { continue }
                if (($child.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { continue }
                $queue.Enqueue([pscustomobject]@{
                    Directory = $child.FullName
                    Depth = $entry.Depth + 1
                })
            }
        } catch {
            Write-Verbose "Пропускаю недоступную вложенную папку: $($entry.Directory)"
        }
    }
}

$selected = $null
foreach ($rule in $rules) {
    foreach ($root in $roots) {
        $directPath = Join-Path $root $rule.FileName
        $ruleDestination = [System.IO.Path]::GetFullPath((Join-Path $targetDirectory $rule.DestinationName))
        if (Test-Path -LiteralPath $directPath -PathType Leaf) {
            $candidate = Get-Item -LiteralPath $directPath
            $candidateFullPath = [System.IO.Path]::GetFullPath($candidate.FullName)
            if ($candidate.Length -ge $MinimumSizeBytes -and
                -not [string]::Equals($candidateFullPath, $ruleDestination, [System.StringComparison]::OrdinalIgnoreCase)) {
                $selected = [pscustomobject]@{
                    File = $candidate
                    DestinationName = $rule.DestinationName
                }
                break
            }
        }

        $matches = @(
            Get-ChildFilesWithinDepth -Path $root -Filter $rule.FileName -MaxDepth 6 |
                Where-Object {
                    $_.Length -ge $MinimumSizeBytes -and
                    -not [string]::Equals(
                        [System.IO.Path]::GetFullPath($_.FullName),
                        $ruleDestination,
                        [System.StringComparison]::OrdinalIgnoreCase
                    )
                } |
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
    if ($fallbackCheckpointPath -and (Test-Path -LiteralPath $fallbackCheckpointPath -PathType Leaf)) {
        Write-Host "Для 100M уже имеется совместимый brain_v6_full.bin; GUI выполнит warm-start: $fallbackCheckpointPath" -ForegroundColor Green
        return
    }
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

    $destinationSize = (Get-Item -LiteralPath $destinationPath).Length
    $destinationSizeText = $destinationSize.ToString('N0')
    Write-Host ('Импортировано: {0} ({1} байт).' -f $destinationPath, $destinationSizeText) -ForegroundColor Green
} catch {
    Remove-Item -LiteralPath $tempPath -Force -ErrorAction SilentlyContinue
    throw "Не удалось безопасно импортировать checkpoint: $($_.Exception.Message)"
}
