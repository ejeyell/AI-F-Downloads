@echo off
setlocal
pushd "%~dp0" || exit /b 1

if /i "%~1"=="--setup" goto setup
if not exist ".venv\app-ready" goto setup
if not exist ".venv\Scripts\pythonw.exe" goto setup
if exist "models\hyperswap_1a_256.onnx" goto launch
if exist "models\simswap_unofficial_512.onnx" if exist "models\crossface_simswap.onnx" goto launch

:setup
echo Setting up AI Face Camera for Windows x64...
echo The first run downloads Python, libraries, and about 865 MB of local models.
echo Model terms and setup details are in README.md.
set "UV_CACHE_DIR=%CD%\.setup\cache"
set "UV_PYTHON_INSTALL_DIR=%CD%\.setup\python"
set "UV_PYTHON_DOWNLOADS=automatic"
if not exist ".venv\Scripts\python.exe" (
    call :create_env
    if errorlevel 1 goto failed
)

call :get_uv
if errorlevel 1 goto failed
".setup\uv.exe" --no-config pip install --python ".venv\Scripts\python.exe" -r launcher\requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -B setup_models.py
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -B -c "import cv2, numpy, onnxruntime; from PySide6.QtMultimedia import QCamera; import main"
if errorlevel 1 goto failed
> ".venv\app-ready" echo Setup completed
if not exist ".venv\app-ready" goto failed
if /i "%~1"=="--setup" goto done

:launch
start "" "%CD%\.venv\Scripts\pythonw.exe" "%CD%\main.py"
if errorlevel 1 goto failed

:done
popd
exit /b 0

:create_env
py -3.11 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 (
    py -3.11 -m venv --without-pip .venv
    exit /b
)
call :get_uv
if errorlevel 1 exit /b 1
".setup\uv.exe" --no-config venv --python 3.11 --managed-python --no-project .venv
if errorlevel 1 (
    echo If Windows blocked the bundled runtime download, install 64-bit Python 3.11
    echo from python.org with the Python launcher enabled, then run this file again.
    exit /b 1
)
exit /b 0

:get_uv
if exist ".setup\uv.exe" exit /b 0
if not exist ".setup" (
    mkdir ".setup"
    if errorlevel 1 exit /b 1
)
curl.exe --fail --silent --show-error --location --retry 2 --output ".setup\uv.zip" "https://github.com/astral-sh/uv/releases/download/0.9.18/uv-x86_64-pc-windows-msvc.zip"
if errorlevel 1 exit /b 1
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference = 'Stop'; $stream = [IO.File]::OpenRead([IO.Path]::Combine([Environment]::CurrentDirectory, '.setup\uv.zip')); try { $sha = [Security.Cryptography.SHA256]::Create(); $hash = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', ''); if ($hash -ne '28cbe5d30907a774bfe27a517a39b494ec6f7d3816bda8bbf6f9645490449182') { throw 'The downloaded setup utility failed verification.' } } finally { $stream.Dispose() }"
if errorlevel 1 exit /b 1
tar.exe -xf ".setup\uv.zip" -C ".setup" uv.exe
if errorlevel 1 exit /b 1
exit /b 0

:failed
echo.
echo Setup or launch did not complete. Check the error above and try again.
if /i not "%~1"=="--setup" pause
popd
exit /b 1
