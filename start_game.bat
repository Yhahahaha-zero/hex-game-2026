@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist "hex_game.py" (
    echo [ERROR] hex_game.py was not found next to this launcher.
    pause
    exit /b 1
)

rem Support --gpu (RTX 5060 BF16 GPU-PUCT) and --pro (2000ms CPU Shared-Tree)
set "CHECK_ONLY="
set "USE_GPU="
if /i "%~1"=="--gpu" (
    set "USE_GPU=1"
    set "HEX_COMPETITION_PROFILE=%CD%\competition_profile.gpu_worldclass.json"
    echo [INFO] World-Class GPU mode: RTX 5060 BF16 DAG-PUCT + 3-way H-Search [3000ms adaptive]
) else if /i "%~1"=="--pro" (
    set "HEX_COMPETITION_PROFILE=%CD%\competition_profile.unlimited_pro.json"
    echo [INFO] Pro mode enabled: competition_profile.unlimited_pro.json [2000ms / 12t Shared-Tree]
) else if /i "%~1"=="--check" (
    set "CHECK_ONLY=1"
)
if /i "%~2"=="--check" set "CHECK_ONLY=1"

rem Find the strongest usable Python interpreter:
rem 0) When --gpu is requested (or isolated CUDA venv exists with pygame+cuda), prefer ..\artifacts\venv_cuda.
rem 1) Prefer an interpreter with pygame + onnxruntime (enables HexNetV6 ONNX + C11 Shared-Tree).
rem 2) Next prefer pygame + torch (enables HexNetV5 fallback + C11).
rem 3) Otherwise fall back to .venv or system Python with pygame/pip (pure C11 MCTS).
set "PYTHON_EXE="
set "PYTHON_ARGS="
if defined USE_GPU (
    if exist "..\artifacts\venv_cuda\Scripts\python.exe" (
        "%CD%\..\artifacts\venv_cuda\Scripts\python.exe" -c "import pygame, torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
        if not errorlevel 1 (
            set "PYTHON_EXE=%CD%\..\artifacts\venv_cuda\Scripts\python.exe"
            set "PYTHON_ARGS="
            goto :python_found
        )
    )
    echo [WARN] RTX 5060 CUDA venv unavailable; falling back to CPU Shared-Tree + HexNetV6 ONNX...
)
if exist ".venv\Scripts\python.exe" (
    "%CD%\.venv\Scripts\python.exe" -c "import pygame, onnxruntime" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
        set "PYTHON_ARGS="
        goto :python_found
    )
)

for /f "delims=" %%P in ('where py 2^>nul') do (
    "%%~P" -3 -c "import pygame, onnxruntime" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%%~P"
        set "PYTHON_ARGS=-3"
        goto :python_found
    )
)

for /f "delims=" %%P in ('where python 2^>nul') do (
    "%%~P" -c "import pygame, onnxruntime" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%%~P"
        set "PYTHON_ARGS="
        goto :python_found
    )
)

if exist ".venv\Scripts\python.exe" (
    "%CD%\.venv\Scripts\python.exe" -c "import pygame, torch" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
        set "PYTHON_ARGS="
        goto :python_found
    )
)

for /f "delims=" %%P in ('where py 2^>nul') do (
    "%%~P" -3 -c "import pygame, torch" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%%~P"
        set "PYTHON_ARGS=-3"
        goto :python_found
    )
)

for /f "delims=" %%P in ('where python 2^>nul') do (
    "%%~P" -c "import pygame, torch" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%%~P"
        set "PYTHON_ARGS="
        goto :python_found
    )
)

if exist ".venv\Scripts\python.exe" (
    "%CD%\.venv\Scripts\python.exe" -c "import pygame" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
        set "PYTHON_ARGS="
        goto :python_found
    )
    "%CD%\.venv\Scripts\python.exe" -m pip --version >nul 2>nul
    if errorlevel 1 (
        "%CD%\.venv\Scripts\python.exe" -m ensurepip --default-pip >nul 2>nul
    )
    "%CD%\.venv\Scripts\python.exe" -m pip --version >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
        set "PYTHON_ARGS="
        goto :python_found
    )
    echo [WARN] .venv exists but lacks pygame and pip; falling back to system Python...
)

for /f "delims=" %%P in ('where py 2^>nul') do (
    "%%~P" -3 -m pip --version >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%%~P"
        set "PYTHON_ARGS=-3"
        goto :python_found
    )
)

for /f "delims=" %%P in ('where python 2^>nul') do (
    "%%~P" -m pip --version >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%%~P"
        set "PYTHON_ARGS="
        goto :python_found
    )
)

for /f "delims=" %%P in ('where python3 2^>nul') do (
    "%%~P" -m pip --version >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=%%~P"
        set "PYTHON_ARGS="
        goto :python_found
    )
)

echo [ERROR] No usable Python with pip was found.
echo         Install Python 3 from https://www.python.org/
echo         and enable "Add python.exe to PATH" plus pip during installation.
echo         Then run this command to verify:
echo             python -m pip --version
pause
exit /b 1

:python_found
"%PYTHON_EXE%" %PYTHON_ARGS% -c "import sys; print('[INFO] Python', sys.version.split()[0], 'at', sys.executable)"

if defined CHECK_ONLY (
    "%PYTHON_EXE%" %PYTHON_ARGS% -c "import pygame; print('[OK] pygame', pygame.version.ver)" 2>nul
    if errorlevel 1 (
        echo [INFO] pygame is not installed. A normal launch will install it.
        exit /b 1
    )
    "%PYTHON_EXE%" %PYTHON_ARGS% -B -c "import onnxruntime as ort; print('[OK] onnxruntime', ort.__version__)" 2>nul
    "%PYTHON_EXE%" %PYTHON_ARGS% -B -c "import torch; from ai.gpu_puct_ai import DEFAULT_V7_PT, DEFAULT_V6_PT, is_gpu_puct_available; ok=is_gpu_puct_available(); m=DEFAULT_V7_PT.name if DEFAULT_V7_PT.is_file() else DEFAULT_V6_PT.name; print('[OK] RTX GPU-PUCT:', torch.cuda.get_device_name(0), 'model=' + m) if ok else None" 2>nul
    "%PYTHON_EXE%" %PYTHON_ARGS% -B -c "from ai.competition_config import load_competition_settings; s=load_competition_settings(); print('[OK] competition profile', s.profile_name, s.ai_engine, s.search_time_limit_ms, s.hard_move_limit_ms)"
    if errorlevel 1 (
        echo [ERROR] competition profile is invalid.
        exit /b 1
    )
    echo [OK] Launcher environment check completed.
    exit /b 0
)

"%PYTHON_EXE%" %PYTHON_ARGS% -c "import pygame" >nul 2>nul
if not errorlevel 1 goto :run

echo [INFO] pygame is not installed. Installing it now...
set "PKG=pygame"
"%PYTHON_EXE%" %PYTHON_ARGS% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 14) else 1)"
if not errorlevel 1 set "PKG=pygame-ce"

echo [INFO] Installing %PKG% from the configured pip source...
"%PYTHON_EXE%" %PYTHON_ARGS% -m pip install --disable-pip-version-check %PKG%
if errorlevel 1 (
    echo [WARN] Default source failed. Retrying with the Aliyun mirror...
    "%PYTHON_EXE%" %PYTHON_ARGS% -m pip install --disable-pip-version-check %PKG% -i https://mirrors.aliyun.com/pypi/simple
)
if errorlevel 1 (
    echo [WARN] Mirror failed. Retrying with official PyPI...
    "%PYTHON_EXE%" %PYTHON_ARGS% -m pip install --disable-pip-version-check %PKG% -i https://pypi.org/simple
)
if errorlevel 1 (
    echo [ERROR] Automatic pygame installation failed.
    echo         Check the network connection, then run manually:
    echo             "%PYTHON_EXE%" %PYTHON_ARGS% -m pip install %PKG%
    pause
    exit /b 1
)

"%PYTHON_EXE%" %PYTHON_ARGS% -c "import pygame" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] pygame was installed but still cannot be imported.
    pause
    exit /b 1
)

:run
"%PYTHON_EXE%" %PYTHON_ARGS% "hex_game.py"
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
