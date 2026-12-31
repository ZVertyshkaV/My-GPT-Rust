[CmdletBinding()]
param([string]$ProjectDirectory = $PSScriptRoot)

$ErrorActionPreference = 'Stop'
$repository = 'ZVertyshkaV/My-GPT-Rust'
$root = (Resolve-Path -LiteralPath $ProjectDirectory).Path
$downloadRoot = Join-Path $root 'ProjectDownloads'
$sourceRoot = Join-Path $root 'ProjectSource'

function Add-Log([string]$Message) {
    $log.AppendText("[$(Get-Date -Format 'HH:mm:ss')] $Message`r`n")
    $log.SelectionStart = $log.TextLength
    $log.ScrollToCaret()
    [System.Windows.Forms.Application]::DoEvents()
}
function Test-AllowedGitHubUri([uri]$Uri) {
    return $Uri.IsAbsoluteUri -and $Uri.Scheme -eq 'https' -and
        $Uri.Host -in @('github.com','raw.githubusercontent.com','codeload.github.com','objects.githubusercontent.com')
}
function Get-ProjectSource {
    $git = Get-Command git -ErrorAction SilentlyContinue
    if (-not $git) {
        throw 'Для безопасного автообновления исходников нужен Git for Windows. Установи Git, перезапусти приложение и повтори команду.'
    }
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    if (Test-Path -LiteralPath (Join-Path $sourceRoot '.git')) {
        $status = & $git.Source -C $sourceRoot status --porcelain
        if ($LASTEXITCODE -ne 0) { throw 'Не удалось проверить Git-проект.' }
        if ($status) { throw 'В ProjectSource есть локальные изменения. Автообновление остановлено, чтобы не затереть твой код.' }
        $branch = (& $git.Source -C $sourceRoot branch --show-current).Trim()
        if ($branch -ne 'main') { throw "Сейчас выбрана ветка '$branch'. Менеджер обновляет только main и не переключает твою ветку." }
        Add-Log 'Проверяю origin и обновляю чистую копию проекта...'
        $origin = (& $git.Source -C $sourceRoot remote get-url origin).Trim()
        if ($origin -notmatch '^(https://github\.com/ZVertyshkaV/My-GPT-Rust(?:\.git)?|git@github\.com:ZVertyshkaV/My-GPT-Rust\.git)$') {
            throw "Непредвиденный Git origin: $origin"
        }
        & $git.Source -C $sourceRoot pull --ff-only origin main
        if ($LASTEXITCODE -ne 0) { throw 'git pull --ff-only завершился ошибкой. Локальная ветка не перезаписана.' }
        Add-Log 'Исходники обновлены через fast-forward; локальные изменения не затронуты.'
        return
    }
    if (Test-Path -LiteralPath $sourceRoot) {
        throw 'ProjectSource существует, но это не Git-репозиторий. Переименуй папку или выбери другое место; она не будет перезаписана.'
    }
    $temp = Join-Path ([IO.Path]::GetTempPath()) ('VertyshkaSource-' + [guid]::NewGuid().ToString('N'))
    $stagedSource = Join-Path $temp 'ProjectSource'
    try {
        New-Item -ItemType Directory -Force -Path $temp | Out-Null
        Add-Log 'Клонирую исходный Git-репозиторий (main, shallow clone)...'
        & $git.Source clone --depth 1 --single-branch --branch main 'https://github.com/ZVertyshkaV/My-GPT-Rust.git' $stagedSource
        if ($LASTEXITCODE -ne 0) { throw 'git clone завершился ошибкой. Повтори попытку после проверки сети.' }
        if (-not (Test-Path -LiteralPath (Join-Path $stagedSource 'gpt_v3_cuda.rs')) -or
            -not (Test-Path -LiteralPath (Join-Path $stagedSource '.git'))) {
            throw 'В скачанном Git-проекте отсутствуют ожидаемые исходники или .git.'
        }
        Move-Item -LiteralPath $stagedSource -Destination $sourceRoot
        Add-Log "Git-проект загружен: $sourceRoot"
        Add-Log 'Теперь эта папка будет обновляться через git pull --ff-only.'
    }
    finally { Remove-Item -LiteralPath $temp -Recurse -Force -ErrorAction SilentlyContinue }
}
function Export-ProjectAudit {
    New-Item -ItemType Directory -Force -Path $downloadRoot | Out-Null
    $lines = [System.Collections.Generic.List[string]]::new()
    $lines.Add('Vertyshka_AI diagnostic report')
    $lines.Add(('Created: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')))
    $lines.Add(('Application directory: ' + $root))
    $lines.Add(('PowerShell: ' + $PSVersionTable.PSVersion))
    $lines.Add(('OS: ' + [Environment]::OSVersion.VersionString))
    $lines.Add('')
    $lines.Add('[Application files]')
    foreach ($name in @('Vertyshka_AI.exe','vertyshka-build-mode.txt','Start_Vertyshka_AI.ps1','Import_Vertyshka_Weights.ps1')) {
        $file = Join-Path $root $name
        if (Test-Path -LiteralPath $file -PathType Leaf) {
            $item = Get-Item -LiteralPath $file
            $lines.Add(('{0}: {1} bytes; modified {2}' -f $name,$item.Length,$item.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss')))
            if ($name -eq 'Vertyshka_AI.exe') { try { $lines.Add(('  FileVersion: ' + $item.VersionInfo.FileVersion)) } catch {} }
        } else { $lines.Add($name + ': MISSING') }
    }
    $lines.Add('')
    $lines.Add('[Model checkpoints and corpora]')
    foreach ($pattern in @('brain*.bin','*.best.bin','rus_corpus.txt','rust_corpus.txt','sft.jsonl','memory.txt')) {
        foreach ($item in (Get-ChildItem -LiteralPath $root -Filter $pattern -File -ErrorAction SilentlyContinue)) {
            $lines.Add(('{0}: {1} bytes; modified {2}' -f $item.Name,$item.Length,$item.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss')))
        }
    }
    $lines.Add('')
    $lines.Add('[NVIDIA / CUDA]')
    $lines.Add(('CUDA_PATH: ' + $env:CUDA_PATH))
    $nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvidia) {
        $gpu = & $nvidia.Source --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv,noheader 2>&1
        $lines.Add(('GPU query: ' + ($gpu | Out-String).Trim()))
    } else { $lines.Add('nvidia-smi: NOT FOUND') }

    # Check runtime DLLs separately from nvcc: Toolkit compiler and runtime are different components.
    $cudaCandidates = [System.Collections.Generic.List[string]]::new()
    $cudaCandidates.Add($root)
    if ($env:CUDA_PATH) {
        $cudaCandidates.Add((Join-Path $env:CUDA_PATH 'bin'))
        $cudaCandidates.Add((Join-Path $env:CUDA_PATH 'bin\x64'))
    }
    $cudaRoot = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path -LiteralPath $cudaRoot) {
        Get-ChildItem -LiteralPath $cudaRoot -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            ForEach-Object {
                $cudaCandidates.Add((Join-Path $_.FullName 'bin'))
                $cudaCandidates.Add((Join-Path $_.FullName 'bin\x64'))
            }
    }
    foreach ($pathEntry in ($env:PATH -split ';')) {
        if ($pathEntry) { $cudaCandidates.Add($pathEntry.Trim('"')) }
    }
    $cudaPairs = @(
        @{ Runtime = 'cudart64_13.dll'; Blas = 'cublas64_13.dll' },
        @{ Runtime = 'cudart64_12.dll'; Blas = 'cublas64_12.dll' },
        @{ Runtime = 'cudart64_110.dll'; Blas = 'cublas64_11.dll' },
        @{ Runtime = 'cudart64_102.dll'; Blas = 'cublas64_10.dll' },
        @{ Runtime = 'cudart64_101.dll'; Blas = 'cublas64_10.dll' }
    )
    $cudaReady = $false
    foreach ($candidate in ($cudaCandidates | Select-Object -Unique)) {
        foreach ($pair in $cudaPairs) {
            $runtimePath = Join-Path $candidate $pair.Runtime
            $blasPath = Join-Path $candidate $pair.Blas
            if ((Test-Path -LiteralPath $runtimePath -PathType Leaf) -and (Test-Path -LiteralPath $blasPath -PathType Leaf)) {
                $lines.Add(('CUDA Runtime: ' + $runtimePath))
                $lines.Add(('cuBLAS: ' + $blasPath))
                $cudaReady = $true
                break
            }
        }
        if ($cudaReady) { break }
    }
    if (-not $cudaReady) {
        $lines.Add('CUDA Runtime + cuBLAS DLL pair: NOT FOUND in app folder, CUDA_PATH, standard Toolkit folders or PATH')
    }

    $nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
    if ($nvcc) { $lines.Add(('nvcc compiler: ' + $nvcc.Source)) } else { $lines.Add('nvcc compiler: NOT FOUND in PATH (required only for local builds)') }
    $lines.Add('')
    $lines.Add('[Build tools]')
    $gitCommand = Get-Command git -ErrorAction SilentlyContinue
    if ($gitCommand) {
        $gitVersion = & $gitCommand.Source --version 2>&1
        $lines.Add(('Git for Windows: ' + ($gitVersion | Out-String).Trim()))
    } else { $lines.Add('Git for Windows: NOT FOUND') }
    $cscCommand = Get-Command csc.exe -ErrorAction SilentlyContinue
    if ($cscCommand) { $cscFound = $cscCommand.Source }
    else {
        $cscCandidates = @(
            (Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'),
            (Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe')
        )
        $cscFound = $cscCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        if (-not $cscFound) {
            $vsRoot = Join-Path $env:ProgramFiles 'Microsoft Visual Studio'
            if (Test-Path -LiteralPath $vsRoot) {
                $cscFound = Get-ChildItem -LiteralPath $vsRoot -Filter csc.exe -File -Recurse -ErrorAction SilentlyContinue |
                    Where-Object { $_.FullName -match 'Roslyn' } |
                    Select-Object -First 1 -ExpandProperty FullName
            }
        }
    }
    $lines.Add(('C# compiler: ' + $(if ($cscFound) { $cscFound } else { 'NOT FOUND (required only for local GUI builds)' })))
    $clCommand = Get-Command cl.exe -ErrorAction SilentlyContinue
    $clFound = if ($clCommand) { $clCommand.Source } else { $null }
    if (-not $clFound -and $env:VCToolsInstallDir) {
        $candidateCl = Join-Path $env:VCToolsInstallDir 'bin\Hostx64\x64\cl.exe'
        if (Test-Path -LiteralPath $candidateCl) { $clFound = $candidateCl }
    }
    if ($clFound) { $lines.Add(('MSVC C++ compiler: ' + $clFound)) }
    else { $lines.Add('MSVC C++ compiler: NOT FOUND in current PATH / VCToolsInstallDir (required only for local CUDA builds)') }
    $lines.Add('')
    $lines.Add('[Source repository]')
    if (Test-Path -LiteralPath (Join-Path $sourceRoot '.git')) {
        $branch = & git -C $sourceRoot branch --show-current 2>&1
        $status = & git -C $sourceRoot status --short 2>&1
        $commit = & git -C $sourceRoot log -1 --oneline 2>&1
        $lines.Add(('Branch: ' + ($branch | Out-String).Trim()))
        $lines.Add(('Last commit: ' + ($commit | Out-String).Trim()))
        $lines.Add(('Working tree: ' + $(if ($status) { ($status | Out-String).Trim() } else { 'clean' })))
    } else { $lines.Add('ProjectSource: not cloned') }
    $report = Join-Path $downloadRoot ('Vertyshka_DIAGNOSTICS_' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.txt')
    [IO.File]::WriteAllLines($report, $lines, [Text.UTF8Encoding]::new($false))
    Add-Log "Отчёт диагностики сохранён: $report"
    $message = 'Отчёт создан:' + [Environment]::NewLine + $report + [Environment]::NewLine + [Environment]::NewLine + 'Он содержит локальные пути и сведения о системе. Проверь его перед отправкой кому-либо.'
    [Windows.Forms.MessageBox]::Show($message,'Диагностика проекта','OK','Information') | Out-Null
    Start-Process notepad.exe -ArgumentList ('"{0}"' -f $report)
}
function Open-OfficialDependencyPage([string]$Name) {
    $pages = @{
        CUDA = 'https://developer.nvidia.com/cuda-downloads'
        Git = 'https://git-scm.com/download/win'
        VisualStudio = 'https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022'
    }
    if (-not $pages.ContainsKey($Name)) { throw 'Неизвестная страница зависимости.' }
    Add-Log ("Открываю официальный сайт: " + $Name)
    Start-Process $pages[$Name]
}
function Save-ProjectDownload {
    $raw = $urlBox.Text.Trim()
    $uri = $null
    if (-not [uri]::TryCreate($raw, [UriKind]::Absolute, [ref]$uri) -or -not (Test-AllowedGitHubUri $uri)) {
        throw 'Разрешены только HTTPS-ссылки с github.com, raw.githubusercontent.com, codeload.github.com или objects.githubusercontent.com.'
    }
    $name = $nameBox.Text.Trim()
    if (-not $name -or $name -match '[\\/:*?"<>|]' -or $name -in @('.', '..')) { throw 'Укажи безопасное имя файла без пути.' }
    New-Item -ItemType Directory -Force -Path $downloadRoot | Out-Null
    $target = Join-Path $downloadRoot $name
    if (Test-Path -LiteralPath $target) { throw "Файл уже существует: $target. Переименуй загрузку; существующий файл не перезаписывается." }
    Add-Log "Скачиваю $name ..."
    Invoke-WebRequest -Uri $uri -OutFile $target -TimeoutSec 600 -UseBasicParsing
    if (-not (Test-Path -LiteralPath $target) -or (Get-Item -LiteralPath $target).Length -eq 0) { throw 'Загруженный файл пустой.' }
    $expected = $hashBox.Text.Trim().ToLowerInvariant()
    if ($expected) {
        if ($expected -notmatch '^[a-f0-9]{64}$') { Remove-Item -LiteralPath $target -Force; throw 'SHA-256 должен содержать ровно 64 hex-символа.' }
        $actual = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $expected) { Remove-Item -LiteralPath $target -Force; throw 'SHA-256 не совпал. Файл удалён.' }
    }
    Add-Log "Готово: $target"
}
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$form = New-Object System.Windows.Forms.Form
$form.Text = 'Vertyshka_AI — инструменты проекта'
$form.StartPosition = 'CenterScreen'
$form.Size = New-Object System.Drawing.Size(850, 610)
$form.MinimumSize = New-Object System.Drawing.Size(760, 540)
$form.BackColor = [Drawing.Color]::FromArgb(20,25,34)
$form.ForeColor = [Drawing.Color]::White
$form.Font = New-Object Drawing.Font('Segoe UI', 9)
$layout = New-Object Windows.Forms.TableLayoutPanel
$layout.Dock = 'Fill'; $layout.Padding = New-Object Windows.Forms.Padding(16); $layout.ColumnCount = 1; $layout.RowCount = 5
$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Absolute, 64)))
$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Absolute, 54)))
$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Absolute, 116)))
$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Absolute, 48)))
$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Percent, 100)))
$form.Controls.Add($layout)
$title = New-Object Windows.Forms.Label
$title.Text = 'Загрузка и обслуживание исходного проекта'; $title.Dock = 'Fill'; $title.Font = New-Object Drawing.Font('Segoe UI', 14, [Drawing.FontStyle]::Bold)
$layout.Controls.Add($title,0,0)
$sourcePanel = New-Object Windows.Forms.FlowLayoutPanel
$sourcePanel.Dock='Fill'; $sourcePanel.WrapContents=$false
$sourceButton = New-Object Windows.Forms.Button
$sourceButton.Text='Скачать / обновить исходники из GitHub'; $sourceButton.AutoSize=$true; $sourceButton.Height=36
$sourcePanel.Controls.Add($sourceButton)
$openSource = New-Object Windows.Forms.Button
$openSource.Text='Открыть папку исходников'; $openSource.AutoSize=$true; $openSource.Height=36
$sourcePanel.Controls.Add($openSource)
$layout.Controls.Add($sourcePanel,0,1)
$group = New-Object Windows.Forms.GroupBox
$group.Text='Загрузить файл в ProjectDownloads'; $group.Dock='Fill'; $group.ForeColor=[Drawing.Color]::White
$grid = New-Object Windows.Forms.TableLayoutPanel
$grid.Dock='Fill'; $grid.Padding=New-Object Windows.Forms.Padding(8); $grid.ColumnCount=2; $grid.RowCount=4
$grid.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Absolute,100)))
$grid.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Percent,100)))
foreach($i in 1..4){$grid.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Absolute,25)))}
foreach($pair in @(@('HTTPS URL','url'),@('Имя файла','name'),@('SHA-256 (необязательно)','hash'))){
    $label=New-Object Windows.Forms.Label; $label.Text=$pair[0]; $label.Dock='Fill'; $label.TextAlign='MiddleLeft'; $grid.Controls.Add($label,0,([array]::IndexOf(@('HTTPS URL','Имя файла','SHA-256 (необязательно)'),$pair[0])))
}
$urlBox=New-Object Windows.Forms.TextBox; $urlBox.Dock='Fill'; $urlBox.Text='https://github.com/'
$nameBox=New-Object Windows.Forms.TextBox; $nameBox.Dock='Fill'; $nameBox.Text='download.bin'
$hashBox=New-Object Windows.Forms.TextBox; $hashBox.Dock='Fill'
$grid.Controls.Add($urlBox,1,0); $grid.Controls.Add($nameBox,1,1); $grid.Controls.Add($hashBox,1,2)
$note=New-Object Windows.Forms.Label; $note.Text='Только HTTPS и официальные GitHub-хосты. Существующие файлы не перезаписываются.'; $note.Dock='Fill'; $note.ForeColor=[Drawing.Color]::LightGray; $grid.Controls.Add($note,1,3)
$group.Controls.Add($grid); $layout.Controls.Add($group,0,2)
$actions=New-Object Windows.Forms.FlowLayoutPanel; $actions.Dock='Fill'; $actions.WrapContents=$false; $actions.AutoScroll=$true
$downloadButton=New-Object Windows.Forms.Button; $downloadButton.Text='Скачать файл'; $downloadButton.AutoSize=$true; $downloadButton.Height=34
$actions.Controls.Add($downloadButton)
$openDownloads=New-Object Windows.Forms.Button; $openDownloads.Text='Открыть ProjectDownloads'; $openDownloads.AutoSize=$true; $openDownloads.Height=34
$actions.Controls.Add($openDownloads)
$auditButton = New-Object System.Windows.Forms.Button; $auditButton.Text='Проверить окружение / отчёт'; $auditButton.AutoSize=$true; $auditButton.Height=34
$actions.Controls.Add($auditButton)
$cudaButton = New-Object System.Windows.Forms.Button; $cudaButton.Text='CUDA Toolkit'; $cudaButton.AutoSize=$true; $cudaButton.Height=34
$actions.Controls.Add($cudaButton)
$gitButton = New-Object System.Windows.Forms.Button; $gitButton.Text='Git for Windows'; $gitButton.AutoSize=$true; $gitButton.Height=34
$actions.Controls.Add($gitButton)
$vsButton = New-Object System.Windows.Forms.Button; $vsButton.Text='Visual Studio Build Tools'; $vsButton.AutoSize=$true; $vsButton.Height=34
$actions.Controls.Add($vsButton)
$layout.Controls.Add($actions,0,3)
$log=New-Object Windows.Forms.TextBox; $log.Multiline=$true; $log.ReadOnly=$true; $log.ScrollBars='Vertical'; $log.Dock='Fill'; $log.BackColor=[Drawing.Color]::FromArgb(12,16,22); $log.ForeColor=[Drawing.Color]::Gainsboro
$layout.Controls.Add($log,0,4)
$sourceButton.Add_Click({ try { $sourceButton.Enabled=$false; Get-ProjectSource } catch { Add-Log ('ОШИБКА: '+$_.Exception.Message); [Windows.Forms.MessageBox]::Show($_.Exception.Message,'Загрузка исходников','OK','Error') } finally { $sourceButton.Enabled=$true } })
$openSource.Add_Click({ if(Test-Path $sourceRoot){Start-Process explorer.exe -ArgumentList ('"{0}"' -f $sourceRoot)}else{[Windows.Forms.MessageBox]::Show('Сначала скачай исходники.','Проект')} })
$downloadButton.Add_Click({ try { $downloadButton.Enabled=$false; Save-ProjectDownload } catch { Add-Log ('ОШИБКА: '+$_.Exception.Message); [Windows.Forms.MessageBox]::Show($_.Exception.Message,'Загрузка файла','OK','Error') } finally { $downloadButton.Enabled=$true } })
$openDownloads.Add_Click({ New-Item -ItemType Directory -Force -Path $downloadRoot | Out-Null; Start-Process explorer.exe -ArgumentList ('"{0}"' -f $downloadRoot) })
$auditButton.Add_Click({ try { $auditButton.Enabled=$false; Export-ProjectAudit } catch { Add-Log ('ОШИБКА: '+$_.Exception.Message); [Windows.Forms.MessageBox]::Show($_.Exception.Message,'Диагностика проекта','OK','Error') } finally { $auditButton.Enabled=$true } })
$cudaButton.Add_Click({ try { Open-OfficialDependencyPage 'CUDA' } catch { Add-Log ('ОШИБКА: '+$_.Exception.Message) } })
$gitButton.Add_Click({ try { Open-OfficialDependencyPage 'Git' } catch { Add-Log ('ОШИБКА: '+$_.Exception.Message) } })
$vsButton.Add_Click({ try { Open-OfficialDependencyPage 'VisualStudio' } catch { Add-Log ('ОШИБКА: '+$_.Exception.Message) } })
Add-Log "Рабочая папка приложения: $root"
Add-Log 'Исходники скачиваются отдельно в ProjectSource; веса и корпуса не перезаписываются.'
[void]$form.ShowDialog()
