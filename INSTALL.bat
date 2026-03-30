@echo off
echo.
echo ============================================================
echo   Educational Early Warning System - Installer
echo   Makerere University, Department of Computer Science
echo ============================================================
echo.

set SOURCE=%~dp0dist\EarlyWarningSystem

if not exist "%SOURCE%\EarlyWarningSystem.exe" (
    echo ERROR: Could not find EarlyWarningSystem.exe
    echo Expected location: %SOURCE%\EarlyWarningSystem.exe
    pause
    exit /b 1
)

echo Copying application to C:\EarlyWarningSystem\ ...
if not exist "C:\EarlyWarningSystem" mkdir "C:\EarlyWarningSystem"
xcopy /E /I /Y "%SOURCE%\*" "C:\EarlyWarningSystem\"

echo.
echo Verifying installation...
set MISSING=0
if not exist "C:\EarlyWarningSystem\EarlyWarningSystem.exe"        (echo MISSING: EarlyWarningSystem.exe & set MISSING=1)
if not exist "C:\EarlyWarningSystem\exam_score_predictor.treelite" (echo MISSING: exam_score_predictor.treelite & set MISSING=1)
if not exist "C:\EarlyWarningSystem\distraction_pca_scaler.pkl"    (echo MISSING: distraction_pca_scaler.pkl & set MISSING=1)
if not exist "C:\EarlyWarningSystem\distraction_pca.pkl"           (echo MISSING: distraction_pca.pkl & set MISSING=1)
if not exist "C:\EarlyWarningSystem\label_encoders.pkl"            (echo MISSING: label_encoders.pkl & set MISSING=1)

if %MISSING%==1 (
    echo.
    echo ERROR: Some files are missing.
    pause
    exit /b 1
)

echo   All required files verified.
echo.
echo Creating Desktop shortcut...

echo $ws = New-Object -ComObject WScript.Shell > "%TEMP%\make_shortcut.ps1"
echo $desktop = [Environment]::GetFolderPath('Desktop') >> "%TEMP%\make_shortcut.ps1"
echo $s = $ws.CreateShortcut($desktop + '\Early Warning System.lnk') >> "%TEMP%\make_shortcut.ps1"
echo $s.TargetPath = 'C:\EarlyWarningSystem\EarlyWarningSystem.exe' >> "%TEMP%\make_shortcut.ps1"
echo $s.WorkingDirectory = 'C:\EarlyWarningSystem' >> "%TEMP%\make_shortcut.ps1"
echo $s.Description = 'Educational Early Warning System' >> "%TEMP%\make_shortcut.ps1"
echo $s.Save() >> "%TEMP%\make_shortcut.ps1"

powershell -ExecutionPolicy Bypass -File "%TEMP%\make_shortcut.ps1"
del "%TEMP%\make_shortcut.ps1"

echo   Desktop shortcut created.
echo.
echo ============================================================
echo   Installation complete!
echo   Double-click "Early Warning System" on your Desktop.
echo ============================================================
echo.
pause