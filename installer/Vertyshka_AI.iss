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
SetupIconFile=..\dist\Vertyshka_AI-Windows-x64-100M\Vertyshka_AI.exe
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
OutputManifestFile=no

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"; GroupDescription: "Дополнительные задачи:"; Flags: unchecked

[Files]
; Только файлы приложения. Checkpoint, корпуса, SFT, memory и workspace в установщик не входят.
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\Vertyshka_AI.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\Start_Vertyshka_AI.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\Import_Vertyshka_Weights.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\README_DESKTOP_RU.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\Vertyshka_AI-Windows-x64-100M\vertyshka-build-mode.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Vertyshka_AI"; Filename: "{app}\Vertyshka_AI.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Vertyshka_AI"; Filename: "{app}\Vertyshka_AI.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\Vertyshka_AI.exe"; Description: "Запустить Vertyshka_AI"; WorkingDir: "{app}"; Flags: postinstall nowait skipifsilent
