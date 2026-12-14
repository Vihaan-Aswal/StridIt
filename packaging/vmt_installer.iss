; Per-user Inno Setup installer template for StridIt (M6B-02, P-11).
; No administrator privileges required (PrivilegesRequired=lowest).
;
; Build with:
;   ISCC.exe /DSourceDir="D:\Video Masking Project Downloads\build\dist\StridIt" packaging\vmt_installer.iss

#ifndef SourceDir
  #define SourceDir "D:\Video Masking Project Downloads\build\dist\StridIt"
#endif

[Setup]
AppId=StridIt
AppName=StridIt
AppVersion=1.0.0
AppPublisher=Vihaan Aswal (Non-commercial use only)
DefaultDirName={localappdata}\Programs\StridIt
DefaultGroupName=StridIt
PrivilegesRequired=lowest
OutputDir=D:\Video Masking Project Downloads\build
OutputBaseFilename=StridIt-1.0.0-win64-setup
Compression=lzma2/fast
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile={#SourceDir}\THIRD_PARTY_LICENSES.txt
UninstallDisplayIcon={app}\StridIt.exe

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\StridIt"; Filename: "{app}\StridIt.exe"
Name: "{autodesktop}\StridIt"; Filename: "{app}\StridIt.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\StridIt.exe"; Description: "Launch StridIt"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Clean runtime sessions, logs, and config under %LOCALAPPDATA%\StridIt
Type: filesandordirs; Name: "{localappdata}\StridIt\sessions"
Type: filesandordirs; Name: "{localappdata}\StridIt\logs"
Type: files; Name: "{localappdata}\StridIt\config.json"
