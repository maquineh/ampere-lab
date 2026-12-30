@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="cpu" goto cpu
if "%~1"=="cuda" goto cuda
echo Usage: neural.cmd cpu or neural.cmd cuda
exit /b 1
:cpu
set "FEATURES=neural"
set "MODEL=model_quantized.onnx"
set "PACKAGE=onnxruntime"
goto setup
:cuda
set "FEATURES=gpu,onnx-cuda"
set "MODEL=model.onnx"
set "PACKAGE=onnxruntime-gpu"
:setup
set "VENV=.venv-ort-%~1"
if not exist "%VENV%\Scripts\python.exe" (
 python -m venv "%VENV%" || exit /b 1
)
"%VENV%\Scripts\python.exe" -m pip install %PACKAGE%==1.22.1 || exit /b 1
"%VENV%\Scripts\python.exe" tools\model.py %~1 || exit /b 1
set "ORT_DYLIB_PATH=%CD%\%VENV%\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"
set "PATH=%CD%\%VENV%\Lib\site-packages\onnxruntime\capi;%PATH%"
set "AMPERE_ONNX_MODEL=%CD%\models\%MODEL%"
set "AMPERE_TOKENIZER=%CD%\models\tokenizer.json"
set "AMPERE_ONNX_DEVICE=%~1"
if not defined AMPERE_DB set "AMPERE_DB=neural-%~1.sqlite"
if not defined AMPERE_ROOT set "AMPERE_ROOT=collections/neural-%~1"
call database.cmd --features %FEATURES%
