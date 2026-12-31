$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

$gui = Get-Content -LiteralPath (Join-Path $root 'GPT_Desktop.cs') -Raw
$updater = Get-Content -LiteralPath (Join-Path $root 'Update_Vertyshka_AI.ps1') -Raw
$installer = Get-Content -LiteralPath (Join-Path $root 'installer\Vertyshka_AI.iss') -Raw
$workflow = Get-Content -LiteralPath (Join-Path $root '.github\workflows\windows-build.yml') -Raw

function Assert-Contains {
    param([string]$Text, [string]$Value, [string]$Failure)
    if (-not $Text.Contains($Value)) { throw $Failure }
}

Assert-Contains $gui 'MakeButton("Проверить обновления"' 'GUI update button is missing.'
Assert-Contains $gui 'CheckForApplicationUpdateAsync(true)' 'GUI button does not perform an explicit update check.'
Assert-Contains $gui 'GetEmbeddedBuildCommit()' 'Local builds without a release number must still be able to check for updates.'
Assert-Contains $gui 'target_commitish' 'Local builds must compare their embedded commit with the latest release commit.'
if ($gui.Contains('CheckForApplicationUpdateAsync();')) {
    throw 'Update checks must not run automatically during application startup.'
}

Assert-Contains $gui '-ExpectedBuild ' 'GUI does not pin the expected release build for the installer helper.'
Assert-Contains $updater 'Vertyshka_AI_Setup.exe' 'Updater does not download the Inno Setup installer.'
Assert-Contains $updater 'Get-FileHash' 'Updater does not verify the downloaded installer SHA-256.'
Assert-Contains $updater '/VERYSILENT' 'Updater does not run the installer silently.'
Assert-Contains $updater 'AppPid' 'Updater does not wait for the application/checkpoint save to finish.'
Assert-Contains $installer 'PrivilegesRequired=lowest' 'Installer must not require administrator privileges.'
Assert-Contains $installer 'Vertyshka_AI-Windows-x64-100M' 'Installer does not package the release 100M application.'
if ([regex]::IsMatch($installer, '(?im)^Source:.*(brain|sft|memory|workspace)')) {
    throw 'Installer must never package checkpoints, SFT data, memory, or workspace files.'
}
Assert-Contains $installer 'rus_corpus.txt' 'Installer is missing its initial Russian training corpus.'
Assert-Contains $installer 'rust_corpus.txt' 'Installer is missing its initial Rust training corpus.'
Assert-Contains $installer 'onlyifdoesntexist' 'Installer must preserve any existing user corpus during repair/update.'

Assert-Contains $workflow 'Inno Setup compiler' 'Windows workflow does not install Inno Setup.'
Assert-Contains $workflow 'dist/Vertyshka_AI_Setup.exe' 'Windows workflow does not publish the installer asset.'
Write-Host 'Updater contract OK: manual check, user consent, SHA-256 verification, silent installer, and preservation of user data.'
