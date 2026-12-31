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
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    if (Test-Path -LiteralPath (Join-Path $sourceRoot '.git')) {
        $git = Get-Command git -ErrorAction SilentlyContinue
        if (-not $git) { throw 'Git не найден. Установи Git for Windows или скачай исходники в новую папку.' }
        $status = & git -C $sourceRoot status --porcelain
        if ($LASTEXITCODE -ne 0) { throw 'Не удалось проверить Git-проект.' }
        if ($status) { throw 'В ProjectSource есть локальные изменения. Автообновление остановлено, чтобы не затереть твой код.' }
        Add-Log 'Проверяю origin и обновляю чистую копию проекта...'
        $origin = (& git -C $sourceRoot remote get-url origin).Trim()
        if ($origin -notmatch '^(https://github\.com/ZVertyshkaV/My-GPT-Rust(?:\.git)?|git@github\.com:ZVertyshkaV/My-GPT-Rust\.git)$') {
            throw "Непредвиденный Git origin: $origin"
        }
        & git -C $sourceRoot pull --ff-only origin main
        if ($LASTEXITCODE -ne 0) { throw 'git pull --ff-only завершился ошибкой. Локальная ветка не перезаписана.' }
        Add-Log 'Исходники обновлены через fast-forward; локальные изменения не затронуты.'
        return
    }
    if (Test-Path -LiteralPath $sourceRoot) {
        throw 'ProjectSource существует, но это не Git-репозиторий. Переименуй папку или выбери другое место; она не будет перезаписана.'
    }
    $temp = Join-Path ([IO.Path]::GetTempPath()) ('VertyshkaSource-' + [guid]::NewGuid().ToString('N'))
    try {
        New-Item -ItemType Directory -Force -Path $temp | Out-Null
        $zip = Join-Path $temp 'source.zip'
        $uri = [uri]'https://codeload.github.com/ZVertyshkaV/My-GPT-Rust/zip/refs/heads/main'
        Add-Log 'Скачиваю исходный проект из официального GitHub...'
        Invoke-WebRequest -Uri $uri -OutFile $zip -TimeoutSec 300 -UseBasicParsing
        if ((Get-Item -LiteralPath $zip).Length -lt 100000) { throw 'Архив исходников слишком маленький или повреждён.' }
        $expanded = Join-Path $temp 'expanded'
        Expand-Archive -LiteralPath $zip -DestinationPath $expanded
        $folder = Get-ChildItem -LiteralPath $expanded -Directory | Select-Object -First 1
        if (-not $folder -or -not (Test-Path (Join-Path $folder.FullName 'gpt_v3_cuda.rs'))) { throw 'В архиве не найдены ожидаемые исходники Vertyshka_AI.' }
        Move-Item -LiteralPath $folder.FullName -Destination $sourceRoot
        Add-Log "Исходники загружены: $sourceRoot"
    }
    finally { Remove-Item -LiteralPath $temp -Recurse -Force -ErrorAction SilentlyContinue }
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
$actions=New-Object Windows.Forms.FlowLayoutPanel; $actions.Dock='Fill'; $actions.WrapContents=$false
$downloadButton=New-Object Windows.Forms.Button; $downloadButton.Text='Скачать файл'; $downloadButton.AutoSize=$true; $downloadButton.Height=34
$actions.Controls.Add($downloadButton)
$openDownloads=New-Object Windows.Forms.Button; $openDownloads.Text='Открыть ProjectDownloads'; $openDownloads.AutoSize=$true; $openDownloads.Height=34
$actions.Controls.Add($openDownloads)
$layout.Controls.Add($actions,0,3)
$log=New-Object Windows.Forms.TextBox; $log.Multiline=$true; $log.ReadOnly=$true; $log.ScrollBars='Vertical'; $log.Dock='Fill'; $log.BackColor=[Drawing.Color]::FromArgb(12,16,22); $log.ForeColor=[Drawing.Color]::Gainsboro
$layout.Controls.Add($log,0,4)
$sourceButton.Add_Click({ try { $sourceButton.Enabled=$false; Get-ProjectSource } catch { Add-Log ('ОШИБКА: '+$_.Exception.Message); [Windows.Forms.MessageBox]::Show($_.Exception.Message,'Загрузка исходников','OK','Error') } finally { $sourceButton.Enabled=$true } })
$openSource.Add_Click({ if(Test-Path $sourceRoot){Start-Process explorer.exe -ArgumentList ('"{0}"' -f $sourceRoot)}else{[Windows.Forms.MessageBox]::Show('Сначала скачай исходники.','Проект')} })
$downloadButton.Add_Click({ try { $downloadButton.Enabled=$false; Save-ProjectDownload } catch { Add-Log ('ОШИБКА: '+$_.Exception.Message); [Windows.Forms.MessageBox]::Show($_.Exception.Message,'Загрузка файла','OK','Error') } finally { $downloadButton.Enabled=$true } })
$openDownloads.Add_Click({ New-Item -ItemType Directory -Force -Path $downloadRoot | Out-Null; Start-Process explorer.exe -ArgumentList ('"{0}"' -f $downloadRoot) })
Add-Log "Рабочая папка приложения: $root"
Add-Log 'Исходники скачиваются отдельно в ProjectSource; веса и корпуса не перезаписываются.'
[void]$form.ShowDialog()
