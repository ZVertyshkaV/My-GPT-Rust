#define AppVersion "1.0.2"
#ifndef BuildNumber
  #define BuildNumber "0"
#endif

[Setup]
AppId={{91B85716-0E75-4F91-A0D2-BC51F4A7E9E2}
AppName=Vertyshka_AI
AppVersion={#AppVersion}
AppVerName=Vertyshka_AI {#AppVersion} (build {#BuildNumber})
AppPublisher=ZVertyshkaV
AppPublisherURL=https://github.com/ZVertyshkaV/My-GPT-Rust
AppSupportURL=https://github.com/ZVertyshkaV/My-GPT-Rust/issues
AppUpdatesURL=https://github.com/ZVertyshkaV/My-GPT-Rust/releases
DefaultDirName={localappdata}\Programs\Vertyshka_AI
DefaultGroupName=Vertyshka_AI
UninstallDisplayName=Vertyshka_AI
UninstallDisplayIcon={app}\Vertyshka_AI.exe
UsePreviousAppDir=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
OutputDir=..\dist
OutputBaseFilename=Vertyshka_AI_Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
CloseApplications=yes
RestartApplications=no
VersionInfoVersion={#AppVersion}.{#BuildNumber}
VersionInfoCompany=ZVertyshkaV
VersionInfoDescription=Vertyshka_AI Windows installer
VersionInfoProductName=Vertyshka_AI
VersionInfoProductVersion={#AppVersion}

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"; GroupDescription: "Дополнительные задачи:"; Flags: unchecked

[Files]
; Приложение и стартовые raw-корпуса. onlyifdoesntexist сохраняет локальные
; корпуса при повторной установке и обновлениях. Checkpoint/SFT/memory/workspace
; никогда не включаются в установщик.
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\Vertyshka_AI.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\Start_Vertyshka_AI.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\Import_Vertyshka_Weights.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\README_DESKTOP_RU.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\vertyshka-build-mode.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\rus_corpus.txt"; DestDir: "{app}"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\rust_corpus.txt"; DestDir: "{app}"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\agent_corpus.txt"; DestDir: "{app}"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\math_corpus.txt"; DestDir: "{app}"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\eng_corpus.txt"; DestDir: "{app}"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\source-licenses\*"; DestDir: "{app}\source-licenses"; Flags: recursesubdirs createallsubdirs onlyifdoesntexist

[Icons]
Name: "{autoprograms}\Vertyshka_AI"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\Start_Vertyshka_AI.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\Vertyshka_AI.exe"
Name: "{autodesktop}\Vertyshka_AI"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\Start_Vertyshka_AI.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\Vertyshka_AI.exe"; Tasks: desktopicon

[Run]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\Start_Vertyshka_AI.ps1"""; Description: "Запустить Vertyshka_AI"; WorkingDir: "{app}"; Flags: postinstall nowait skipifsilent
