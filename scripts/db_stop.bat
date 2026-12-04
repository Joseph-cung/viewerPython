@echo off
rem Stop the local PostgreSQL instance
setlocal
set "PGBIN=C:\Users\RC\pgsql\bin"
set "PGDATA=C:\Users\RC\pgsql\data"

"%PGBIN%\pg_ctl.exe" -D "%PGDATA%" stop -m fast
echo.
pause
