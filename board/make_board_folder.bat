@echo off
rem make_board_folder.bat -- collects everything the PYNQ board test needs into
rem   C:\fpga\board_v3_1024\      (copy this folder to the board)
rem   C:\fpga\board_v3_1024.zip   (same thing as one file, for uploading through Jupyter)
rem Double-click it, or run it from CMD. It only COPIES files; nothing is deleted or changed.

setlocal
set DEST=C:\fpga\board_v3_1024
set OK=1

if not exist "%DEST%\golden_1024" mkdir "%DEST%\golden_1024"
if not exist "%DEST%\xray" mkdir "%DEST%\xray"

call :get "C:\fpga\overlay\xray_v3_1024.bit"                     "%DEST%\"
call :get "C:\fpga\overlay\xray_v3_1024.hwh"                     "%DEST%\"
call :get "C:\fpga\xray-enhance\results\golden_1024\input.pgm"            "%DEST%\golden_1024\"
call :get "C:\fpga\xray-enhance\results\golden_1024\gold_stage1_gaussian.pgm" "%DEST%\golden_1024\"
call :get "C:\fpga\xray-enhance\results\golden_1024\gold_stage2_clahe.pgm"    "%DEST%\golden_1024\"
call :get "C:\fpga\xray-enhance\results\golden_1024\gold_stage3_unsharp.pgm"  "%DEST%\golden_1024\"
call :get "C:\fpga\xray-enhance\xray\__init__.py"                "%DEST%\xray\"
call :get "C:\fpga\xray-enhance\xray\config.py"                  "%DEST%\xray\"
call :get "C:\fpga\xray-enhance\xray\pipeline.py"                "%DEST%\xray\"
call :get "C:\fpga\xray-enhance\xray\io_utils.py"                "%DEST%\xray\"
call :get "%~dp0xray_board_test.ipynb"                           "%DEST%\"

if "%OK%"=="0" (
    echo.
    echo SOME FILES ARE MISSING - see the lines above. Nothing was zipped.
    pause
    exit /b 1
)

powershell -NoProfile -Command "Compress-Archive -Path '%DEST%\*' -DestinationPath 'C:\fpga\board_v3_1024.zip' -Force"
echo.
echo Done:
echo   folder  %DEST%
echo   zip     C:\fpga\board_v3_1024.zip
pause
exit /b 0

:get
if exist "%~1" (
    copy /Y "%~1" "%~2" >nul
    echo   copied  %~nx1
) else (
    echo   MISSING %~1
    set OK=0
)
exit /b 0
