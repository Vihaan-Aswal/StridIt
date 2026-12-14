; Optional per-user Inno Setup installer template for VMT (M6B-02, P-11, docs/11 §6 & §8).
; Primary v1 distribution on this PC is the portable onedir bundle with portable.json
; (zero admin rights, zero C:\ writes). If Inno Setup (ISCC.exe) is installed later,
; compile with:
;   ISCC.exe /DSourceDir="D:\Video Masking Project Downloads\build\dist\VMT" packaging\vmt_installer.iss

#ifndef SourceDir
  #define SourceDir "D:\Video Masking Project Downloads\build\dist\VMT"
#endif

[Setup]
AppId=VMT
AppName=VMT
AppVersion=0.3.0
AppPublisher=VMT (Non-commercial use only)
DefaultDirName={localappdata}\Programs\VMT
DefaultGroupName=VMT
PrivilegesRequired=lowest
OutputDir=D:\Video Masking Project Downloads\build\installer
OutputBaseFilename=VMT-0.3.0-win64-setup
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
LicenseFile={#SourceDir}\THIRD_PARTY_LICENSES.txt

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\VMT"; Filename: "{app}\VMT.exe"
Name: "{autodesktop}\VMT"; Filename: "{app}\VMT.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"; Flags: unchecked

[UninstallDelete]
; Clean runtime sessions, logs, and config under %LOCALAPPDATA%\VMT (docs/11 §8, T-I01)
Type: filesandordirs; Name: "{localappdata}\VMT\sessions"
Type: filesandordirs; Name: "{localappdata}\VMT\logs"
Type: files; Name: "{localappdata}\VMT\config.json"
