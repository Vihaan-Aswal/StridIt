; Per-user Inno Setup 7 installer for StridIt (Wave 4, P-11, P-17, v1.2.1).
; No administrator privileges required (PrivilegesRequired=lowest).
;
; Build with:
;   ISCC.exe /DSourceDir="..\.stridit_dev\build\dist\StridIt" packaging\stridit_installer.iss

#define MyAppVersion "1.2.1"

#ifndef SourceDir
  #define SourceDir "..\.stridit_dev\build\dist\StridIt"
#endif

#ifndef IconFile
  #define IconFile "..\.stridit_dev\build\stridit.ico"
#endif

#ifndef WizardImage
  #define WizardImage "..\.stridit_dev\build\wizard_sidebar.bmp"
#endif

#ifndef WizardSmallImage
  #define WizardSmallImage "..\.stridit_dev\build\wizard_small.bmp"
#endif

[Setup]
AppId=StridIt
AppName=StridIt
AppVersion={#MyAppVersion}
AppVerName=StridIt {#MyAppVersion}
AppPublisher=Vihaan Aswal (Non-commercial use only)
AppPublisherURL=https://github.com/Vihaan-Aswal/StridIt
AppSupportURL=https://github.com/Vihaan-Aswal/StridIt/issues
DefaultDirName={localappdata}\Programs\StridIt
DefaultGroupName=StridIt
PrivilegesRequired=lowest
DisableWelcomePage=no
WizardStyle=modern dark hidebevels
WizardBackColor=#181818
WizardImageStretch=yes
#if FileExists(WizardImage)
WizardImageFile={#WizardImage}
#endif
#if FileExists(WizardSmallImage)
WizardSmallImageFile={#WizardSmallImage}
#endif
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
Name: "{code:GetDataDir}"; Flags: uninsneveruninstall
Name: "{code:GetDataDir}\models"; Flags: uninsneveruninstall
Name: "{code:GetDataDir}\exports"; Flags: uninsneveruninstall

[Files]
; Exclude portable.json so installed builds always honor HKCU\Software\StridIt\DataDir
Source: "{#SourceDir}\*"; DestDir: "{app}"; Excludes: "portable.json,data\*"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\StridIt\StridIt"; Filename: "{app}\StridIt.exe"; AppUserModelID: "StridIt.Desktop.App"
Name: "{autoprograms}\StridIt\Uninstall StridIt"; Filename: "{uninstallexe}"
Name: "{autodesktop}\StridIt"; Filename: "{app}\StridIt.exe"; AppUserModelID: "StridIt.Desktop.App"; Tasks: desktopicon

[Registry]
; Installed-mode app data path read by src/stridit/core/paths.py (models live in DataDir\models)
Root: HKCU; Subkey: "Software\StridIt"; ValueType: string; ValueName: "DataDir"; ValueData: "{code:GetDataDir}"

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
  HasExplicitDataDir: Boolean;
  LastAutoDataDir: string;

function ExplicitDataDir(): string;
var
  ParamVal: string;
  RegVal: string;
begin
  HasExplicitDataDir := False;
  ParamVal := ExpandConstant('{param:DATADIR|}');
  if Trim(ParamVal) <> '' then
  begin
    HasExplicitDataDir := True;
    Result := RemoveBackslashUnlessRoot(Trim(ParamVal));
    exit;
  end;
  if RegQueryStringValue(HKEY_CURRENT_USER, 'Software\StridIt', 'DataDir', RegVal) and (Trim(RegVal) <> '') then
  begin
    HasExplicitDataDir := True;
    Result := RemoveBackslashUnlessRoot(Trim(RegVal));
    exit;
  end;
  Result := '';
end;

procedure InitializeWizard;
var
  InitDir: string;
begin
  StoragePage := CreateInputDirPage(
    wpSelectDir,
    'Select App Data Folder',
    'Choose where StridIt stores app data, AI models, temp sessions, and default exports.',
    'By default this follows your chosen install folder so everything stays neatly in one place. ' +
    'You can also choose a different drive or click Make New Folder when browsing. ' +
    'Default video export folder can still be changed anytime inside StridIt Settings.',
    False,
    'data'
  );
  StoragePage.Add('App Data && Temp Sessions Folder:');

  InitDir := ExplicitDataDir();
  LastAutoDataDir := '';
  StoragePage.Values[0] := InitDir;
end;

procedure CurPageChanged(CurPageID: Integer);
var
  AutoDir: string;
  CurVal: string;
begin
  if (StoragePage <> nil) and (CurPageID = StoragePage.ID) and (not HasExplicitDataDir) then
  begin
    AutoDir := RemoveBackslashUnlessRoot(AddBackslash(WizardDirValue) + 'data');
    CurVal := RemoveBackslashUnlessRoot(Trim(StoragePage.Values[0]));
    if (CurVal = '') or (CompareText(CurVal, LastAutoDataDir) = 0) then
    begin
      StoragePage.Values[0] := AutoDir;
      LastAutoDataDir := AutoDir;
    end;
  end;
end;

function GetDataDir(Param: string): string;
var
  Explicit: string;
begin
  if (StoragePage <> nil) and (Trim(StoragePage.Values[0]) <> '') then
  begin
    Result := RemoveBackslashUnlessRoot(Trim(StoragePage.Values[0]));
    exit;
  end;
  Explicit := ExplicitDataDir();
  if Explicit <> '' then
    Result := Explicit
  else
    Result := RemoveBackslashUnlessRoot(AddBackslash(WizardDirValue) + 'data');
end;

function IsUnsafeDataDir(const DirPath: string): Boolean;
var
  Norm: string;
  SysDir: string;
begin
  Norm := RemoveBackslashUnlessRoot(Trim(DirPath));
  if Length(Norm) <= 3 then
  begin
    Result := True;
    exit;
  end;
  SysDir := RemoveBackslashUnlessRoot(ExpandConstant('{win}'));
  if CompareText(Norm, SysDir) = 0 then
  begin
    Result := True;
    exit;
  end;
  SysDir := RemoveBackslashUnlessRoot(ExpandConstant('{commonpf}'));
  if CompareText(Norm, SysDir) = 0 then
  begin
    Result := True;
    exit;
  end;
  SysDir := RemoveBackslashUnlessRoot(ExpandConstant('{userpf}'));
  if CompareText(Norm, SysDir) = 0 then
  begin
    Result := True;
    exit;
  end;
  Result := False;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Chosen: string;
begin
  Result := True;
  if (StoragePage <> nil) and (CurPageID = StoragePage.ID) then
  begin
    Chosen := Trim(StoragePage.Values[0]);
    if (Chosen = '') or IsUnsafeDataDir(Chosen) then
    begin
      MsgBox(
        'Please choose a dedicated subfolder for StridIt App Data ' +
        '(drive roots and Windows/Program Files folders cannot be used).',
        mbError,
        MB_OK
      );
      Result := False;
    end;
  end;
end;

procedure DeleteKnownStridItData(const DataDir: string);
var
  Base: string;
begin
  Base := AddBackslash(DataDir);
  DelTree(Base + 'sessions', True, True, True);
  DelTree(Base + 'models', True, True, True);
  DelTree(Base + 'logs', True, True, True);
  DelTree(Base + 'autosave', True, True, True);
  DelTree(Base + 'ui_cache', True, True, True);
  DelTree(Base + 'tmp', True, True, True);
  DeleteFile(Base + 'config.json');
  DeleteFile(Base + 'batch_queue.json');
  RemoveDir(DataDir);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: string;
begin
  { Non-destructive uninstall: preserve user data, settings, and downloaded AI models by default. }
  if CurUninstallStep = usPostUninstall then
  begin
    if RegQueryStringValue(HKEY_CURRENT_USER, 'Software\StridIt', 'DataDir', DataDir) and (Trim(DataDir) <> '') then
    begin
      if not DirExists(DataDir) then
      begin
        RegDeleteKeyIncludingSubkeys(HKEY_CURRENT_USER, 'Software\StridIt');
      end
      else if not UninstallSilent then
      begin
        if MsgBox(
          'Do you also want to delete StridIt app data, sessions, and settings in:' + #13#10 +
          DataDir + #13#10#13#10 +
          'Click No (recommended) to keep your settings and downloaded AI models.',
          mbConfirmation,
          MB_YESNO or MB_DEFBUTTON2
        ) = IDYES then
        begin
          DeleteKnownStridItData(DataDir);
          RegDeleteKeyIncludingSubkeys(HKEY_CURRENT_USER, 'Software\StridIt');
        end;
      end;
    end
    else
    begin
      RegDeleteKeyIncludingSubkeys(HKEY_CURRENT_USER, 'Software\StridIt');
    end;
  end;
end;
