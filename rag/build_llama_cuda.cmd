@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
if errorlevel 1 exit /b 1

setlocal EnableDelayedExpansion
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "PATH=%PATH%;%CUDA_PATH%\bin"

for /f "delims=" %%I in ('where cl') do set "CL_PATH=%%I"
for /f "delims=" %%I in ('where rc') do set "RC_PATH=%%I"
for /f "delims=" %%I in ('where mt') do set "MT_PATH=%%I"

if not defined CL_PATH (
  echo CL_NOT_FOUND
  exit /b 1
)
if not defined RC_PATH (
  echo RC_NOT_FOUND
  exit /b 1
)
if not defined MT_PATH (
  echo MT_NOT_FOUND
  exit /b 1
)

for %%J in ("!CL_PATH!") do set "CL_SHORT=%%~sJ"
for %%J in ("!RC_PATH!") do set "RC_SHORT=%%~sJ"
for %%J in ("!MT_PATH!") do set "MT_SHORT=%%~sJ"
set "CL_FWD=!CL_SHORT:\=/!"
set "RC_FWD=!RC_SHORT:\=/!"
set "MT_FWD=!MT_SHORT:\=/!"

echo CL_SHORT=!CL_SHORT!
echo RC_SHORT=!RC_SHORT!
echo MT_SHORT=!MT_SHORT!
echo CL_FWD=!CL_FWD!
echo RC_FWD=!RC_FWD!
echo MT_FWD=!MT_FWD!

set "FORCE_CMAKE=1"
set "CC=!CL_SHORT!"
set "CXX=!CL_SHORT!"
set "CMAKE_GENERATOR=Ninja"
set "CMAKE_ARGS=-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_C_COMPILER=!CL_FWD! -DCMAKE_CXX_COMPILER=!CL_FWD! -DCMAKE_CUDA_HOST_COMPILER=!CL_FWD! -DCMAKE_RC_COMPILER=!RC_FWD! -DCMAKE_MT=!MT_FWD!"

(if exist "%~dp0.venv\Scripts\python.exe" ("%~dp0.venv\Scripts\python.exe") else (python)) -m pip install --no-cache-dir --no-binary llama-cpp-python llama-cpp-python==0.3.16
exit /b %errorlevel%
