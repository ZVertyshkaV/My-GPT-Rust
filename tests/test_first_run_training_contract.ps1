$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$gui = Get-Content -LiteralPath (Join-Path $root 'GPT_Desktop.cs') -Raw
$rust = Get-Content -LiteralPath (Join-Path $root 'gpt_v3_cuda.rs') -Raw
$installer = Get-Content -LiteralPath (Join-Path $root 'installer\Vertyshka_AI.iss') -Raw
$importer = Get-Content -LiteralPath (Join-Path $root 'Import_Vertyshka_Weights.ps1') -Raw
$workflow = Get-Content -LiteralPath (Join-Path $root '.github\workflows\windows-build.yml') -Raw

foreach ($scriptName in @('Start_Vertyshka_AI.ps1', 'Import_Vertyshka_Weights.ps1', 'Update_Vertyshka_AI.ps1', 'Project_Manager.ps1')) {
    $scriptPath = Join-Path $root $scriptName
    $bytes = [System.IO.File]::ReadAllBytes($scriptPath)
    if ($bytes.Length -lt 3 -or $bytes[0] -ne 0xEF -or $bytes[1] -ne 0xBB -or $bytes[2] -ne 0xBF) {
        throw "$scriptName must be UTF-8 with BOM for Windows PowerShell 5.1."
    }
}

function Assert-Contains {
    param([string]$Text, [string]$Value, [string]$Failure)
    if (-not $Text.Contains($Value)) { throw $Failure }
}

Assert-Contains $gui '--require-checkpoint --auto-train-to 50000' 'Windows GUI must request automatic resumable pretraining to global step 50,000.'
Assert-Contains $gui 'if (model100m) ShowPage("Обучение");' 'The 100M install must open its live training dashboard on startup.'
Assert-Contains $rust '--auto-train-to' 'Rust engine does not implement the automatic training target argument.'
Assert-Contains $rust 'AUTO_TRAIN_START:' 'Rust engine does not report automatic training start.'
Assert-Contains $rust 'INITIAL_CHECKPOINT_SAVED:' 'Fresh model weights must be checkpointed before first-run tokenization/training.'
Assert-Contains $rust 'model.loss = 0.0;' 'Fresh checkpoint must have a finite initial loss header.'
Assert-Contains $rust 'AUTO_TRAIN_DONE:' 'Rust engine does not report automatic training completion.'
Assert-Contains $rust 'gui_event("TRAIN_BEGIN")' 'Automatic training must notify the GUI when training starts.'
Assert-Contains $rust 'gui_event("TRAIN_END")' 'Automatic training must notify the GUI when training ends.'
Assert-Contains $gui 'VERTYSHKA_REQUIRE_CUDA_KERNELS' 'Windows GUI must retain strict CUDA kernel mode.'
Assert-Contains $installer 'Start_Vertyshka_AI.ps1' 'The installer must launch through the checkpoint import/bootstrap script.'
if ([regex]::IsMatch($importer, '(?i)-Depth\s+\d+')) {
    throw 'Checkpoint importer must remain compatible with Windows PowerShell 5.1.'
}
Assert-Contains $workflow 'built-in Windows PowerShell 5.1' 'Windows CI must test the first-run bootstrap in the built-in PowerShell host.'
Assert-Contains $installer 'rus_corpus.txt' 'Installer is missing the starter Russian corpus.'
Assert-Contains $installer 'rust_corpus.txt' 'Installer is missing the starter Rust corpus.'
Assert-Contains $installer 'onlyifdoesntexist' 'Existing local corpora must never be overwritten by installer updates.'
Assert-Contains $installer 'source-licenses' 'The installer must preserve upstream corpus license and source notices.'
Assert-Contains $workflow 'prepare_data.py --only both' 'Windows workflow must generate both starter corpora.'
Assert-Contains $workflow 'python -X utf8' 'Windows CI must use UTF-8 output while preparing the Cyrillic corpus.'
Assert-Contains $workflow '67108864' 'Bundled starter corpora must have an explicit size cap.'
Assert-Contains $workflow 'test_first_run_training_contract.ps1' 'Windows workflow must execute this contract test.'

if ($gui.Contains('Запуск с нуля отключён')) {
    throw 'GUI still blocks fresh first-run training when no 50M source checkpoint exists.'
}

Write-Host 'First-run training contract OK: bundled corpora, fresh 100M boot, resumable target, stop events, and safe user-data preservation.'
