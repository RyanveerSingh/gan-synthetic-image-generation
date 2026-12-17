@echo off
REM Full research pipeline (CPU-friendly settings). Run from the project root:  run_pipeline.bat
REM OMP_NUM_THREADS limits CPU threads per process; small CNNs run faster with fewer threads.
set PY=.venv\Scripts\python.exe
set OMP_NUM_THREADS=5
%PY% -m gan.train_gan --variant baseline --epochs 20 || exit /b 1
%PY% -m gan.train_gan --variant improved --epochs 20 || exit /b 1
%PY% -m gan.evaluate || exit /b 1
%PY% -m gan.downstream --part all --seeds 3 || exit /b 1
%PY% -m gan.make_figures || exit /b 1
if not exist models mkdir models
copy /Y runs\improved\G_ema.pt models\generator.pt
echo Pipeline complete.
