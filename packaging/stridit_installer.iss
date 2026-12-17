; Per-user Inno Setup 7 installer for StridIt 1.0.0 (Wave 4, P-11, P-17).
; No administrator privileges required (PrivilegesRequired=lowest).
;
; Build with:
;   ISCC.exe /DSourceDir="..\.stridit_dev\build\dist\StridIt" packaging\stridit_installer.iss

#define MyAppVersion "1.1.0"

#ifndef SourceDir
  #define SourceDir "..\.stridit_dev\build\dist\StridIt"
#endif

#ifndef IconFile
  #define IconFile "..\.stridit_dev\build\stridit.ico"
#endif

[Setup]
AppId=StridIt
AppName=StridIt
AppVersion={#MyAppVersion}
AppVerName=StridIt {#MyAppVersion}
AppPublisher=Vihaan Aswal (Non-commercial use only)
AppPublisherURL=https://github.com/Vihaan-Aswal/Masking-Tool
AppSupportURL=https://github.com/Vihaan-Aswal/Masking-Tool/issues
DefaultDirName={localappdata}\Programs\StridIt
DefaultGroupName=StridIt
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern dynamic
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\.stridit_dev\build
OutputBaseFilename=StridIt-{#MyAppVersion}-win64-Setup
Compression=lzma2/normal
LZMADictionarySize=65536
LZMANumBlockThreads=4
SolidCompression=yes
LicenseFile={#SourceDir}\THIRD_PARTY_LICENSES.txt
#if FileExists(IconFile)
SetupIconFile={#IconFile}
#endif
UninstallDisplayIcon={app}\StridIt.exe
ChangesAssociations=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"; Flags: unchecked

[Dirs]
Name: "{app}\data"; Flags: uninsneveruninstall
Name: "{app}\data\models"; Flags: uninsneveruninstall
Name: "{app}\data\exports"; Flags: uninsneveruninstall

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Excludes: "portable.json,data\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceDir}\portable.json"; DestDir: "{app}"; Flags: onlyifdoesntexist uninsneveruninstall

[Icons]
Name: "{autoprograms}\StridIt\StridIt"; Filename: "{app}\StridIt.exe"; AppUserModelID: "StridIt.Desktop.App"
Name: "{group}\Uninstall StridIt"; Filename: "{uninstallexe}"
Name: "{autodesktop}\StridIt"; Filename: "{app}\StridIt.exe"; AppUserModelID: "StridIt.Desktop.App"; Tasks: desktopicon

[Registry]
; 3-tier user storage paths read by src/stridit/core/paths.py (Installed mode)
Root: HKCU; Subkey: "Software\StridIt"; ValueType: string; ValueName: "DataDir"; ValueData: "{code:GetDataDir}"
Root: HKCU; Subkey: "Software\StridIt"; ValueType: string; ValueName: "ModelsDir"; ValueData: "{code:GetModelsDir}"
Root: HKCU; Subkey: "Software\StridIt"; ValueType: string; ValueName: "DefaultExportDir"; ValueData: "{code:GetExportDir}"

; Per-user Windows App Paths (Win+R -> stridit & Windows Search indexing; zero admin required)
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\App Paths\StridIt.exe"; ValueType: string; ValueName: ""; ValueData: "{app}\StridIt.exe"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\App Paths\StridIt.exe"; ValueType: string; ValueName: "Path"; ValueData: "{app}"

; Per-user .stridit project file association (never hijacks .json)
Root: HKCU; Subkey: "Software\Classes\.stridit"; ValueType: string; ValueName: ""; ValueData: "StridIt.Project"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\StridIt.Project"; ValueType: string; ValueName: ""; ValueData: "StridIt Project"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\StridIt.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\StridIt.exe,0"
Root: HKCU; Subkey: "Software\Classes\StridIt.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\StridIt.exe"" ""%1"""

[Run]
Filename: "{app}\StridIt.exe"; Description: "Launch StridIt"; Flags: nowait postinstall skipifsilent

[Code]
var
  StoragePage: TInputDirWizardPage;

function DefaultOrParam(const ParamName, RegName, FallbackDir: string): string;
var
  ParamVal: string;
  RegVal: string;
begin
  ParamVal := ExpandConstant('{param:' + ParamName + '|}');
  if Trim(ParamVal) <> '' then
  begin
    Result := RemoveBackslashUnlessRoot(Trim(ParamVal));
    exit;
  end;
  if RegQueryStringValue(HKEY_CURRENT_USER, 'Software\StridIt', RegName, RegVal) and (Trim(RegVal) <> '') then
  begin
    Result := RemoveBackslashUnlessRoot(Trim(RegVal));
    exit;
  end;
  Result := RemoveBackslashUnlessRoot(ExpandConstant(FallbackDir));
end;

procedure InitializeWizard;
begin
  StoragePage := CreateInputDirPage(
    wpSelectDir,
    'Select Storage Folders',
    'Choose where StridIt stores app data, AI model weights, and default exports.',
    'You can keep the defaults or point any folder to a secondary drive (e.g. D:\). ' +
    'Existing custom paths from previous installations are preserved automatically.',
    False,
    ''
  );
  StoragePage.Add('App Data && Temp Sessions Folder:');
  StoragePage.Add('AI Models Folder (EdgeTAM && MatAnyone-E weights):');
  StoragePage.Add('Default Export Folder:');

  StoragePage.Values[0] := DefaultOrParam('DATADIR', 'DataDir', '{localappdata}\StridIt');
  StoragePage.Values[1] := DefaultOrParam('MODELSDIR', 'ModelsDir', '{localappdata}\StridIt\models');
  StoragePage.Values[2] := DefaultOrParam('EXPORTDIR', 'DefaultExportDir', '{userdocs}\StridIt Exports');
end;

function GetDataDir(Param: string): string;
begin
  if StoragePage <> nil then
    Result := RemoveBackslashUnlessRoot(Trim(StoragePage.Values[0]))
  else
    Result := DefaultOrParam('DATADIR', 'DataDir', '{localappdata}\StridIt');
end;

function GetModelsDir(Param: string): string;
begin
  if StoragePage <> nil then
    Result := RemoveBackslashUnlessRoot(Trim(StoragePage.Values[1]))
  else
    Result := DefaultOrParam('MODELSDIR', 'ModelsDir', '{localappdata}\StridIt\models');
end;

function GetExportDir(Param: string): string;
begin
  if StoragePage <> nil then
    Result := RemoveBackslashUnlessRoot(Trim(StoragePage.Values[2]))
  else
    Result := DefaultOrParam('EXPORTDIR', 'DefaultExportDir', '{userdocs}\StridIt Exports');
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: string;
begin
  { Non-destructive uninstall: preserve user data, settings, and downloaded AI models by default. }
  if (CurUninstallStep = usPostUninstall) and (not UninstallSilent) then
  begin
    if RegQueryStringValue(HKEY_CURRENT_USER, 'Software\StridIt', 'DataDir', DataDir) and (Trim(DataDir) <> '') then
    begin
      if DirExists(DataDir) then
      begin
        if MsgBox(
          'Do you also want to delete StridIt app data, sessions, and settings in:' + #13#10 +
          DataDir + #13#10#13#10 +
          'Click No (recommended) to keep your settings and downloaded AI models.',
          mbConfirmation,
          MB_YESNO or MB_DEFBUTTON2
        ) = IDYES then
        begin
          DelTree(DataDir, True, True, True);
          RegDeleteKeyIncludingSubkeys(HKEY_CURRENT_USER, 'Software\StridIt');
        end;
      end;
    end;
  end;
end;
