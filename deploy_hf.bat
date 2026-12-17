@echo off
REM Deploy the web app to a Hugging Face Space (Docker SDK).
REM Prerequisite (once):  hf auth login     (paste a token with WRITE access from
REM                                          https://huggingface.co/settings/tokens)
REM Usage:  deploy_hf.bat <hf-username>
REM Result: https://huggingface.co/spaces/<hf-username>/gan-synthetic-fashion

if "%~1"=="" (
  echo Usage: deploy_hf.bat ^<your-huggingface-username^>
  exit /b 1
)
set SPACE=%~1/gan-synthetic-fashion
set STAGE=%TEMP%\hf_space_stage

REM 1) Collect only what the Space needs into a clean staging folder
if exist "%STAGE%" rmdir /s /q "%STAGE%"
mkdir "%STAGE%"
copy /Y Dockerfile "%STAGE%\" >nul
copy /Y requirements-deploy.txt "%STAGE%\" >nul
copy /Y .dockerignore "%STAGE%\" >nul
copy /Y README_SPACE.md "%STAGE%\README.md" >nul
xcopy /E /I /Q /Y gan "%STAGE%\gan" >nul
xcopy /E /I /Q /Y app "%STAGE%\app" >nul
xcopy /E /I /Q /Y models "%STAGE%\models" >nul
xcopy /E /I /Q /Y results "%STAGE%\results" >nul

REM 2) Create the Space (no error if it already exists) and upload
hf repo create %SPACE% --repo-type space --space-sdk docker --exist-ok || exit /b 1
hf upload %SPACE% "%STAGE%" . --repo-type space --exclude "**/__pycache__/**" --commit-message "Deploy GAN web app" || exit /b 1

echo.
echo Uploaded. The Space now builds the Docker image (about 3-6 minutes).
echo Watch the build logs:  https://huggingface.co/spaces/%SPACE%
echo App URL when ready:    https://%~1-gan-synthetic-fashion.hf.space
