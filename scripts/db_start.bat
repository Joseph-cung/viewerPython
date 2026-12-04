@echo off
rem ---------------------------------------------------------------
rem  Start the local PostgreSQL instance used by the NCQL QA system
rem  Data directory: C:\Users\RC\pgsql\data
rem  Port: 5432
rem ---------------------------------------------------------------
setlocal
set "PGBIN=C:\Users\RC\pgsql\bin"
set "PGDATA=C:\Users\RC\pgsql\data"
set "PGLOG=C:\Users\RC\pgsql\pg.log"

if not exist "%PGBIN%\pg_ctl.exe" (
  echo [ERROR] PostgreSQL not found at %PGBIN%
  pause
  exit /b 1
)

"%PGBIN%\pg_ctl.exe" -D "%PGDATA%" -l "%PGLOG%" -o "-p 5432" start
if errorlevel 1 (
  echo.
  echo [FAILED] Could not start. Check the log: %PGLOG%
) else (
  echo.
  echo [OK] PostgreSQL is running on 127.0.0.1:5432
)
pause
