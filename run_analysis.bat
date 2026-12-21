@echo off
REM Runs notebooks\analysis.ipynb and saves all results (data\clean, app, results\figures)
cd /d "%~dp0notebooks"
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
if errorlevel 1 (
  echo.
  echo Something went wrong. Check that the dataset files are in data\raw\
) else (
  echo.
  echo Done. Results are in data\clean, app and results\figures
)
pause
