@echo off
chcp 65001 >nul
rem VoxCPM2（VOICEVOX 用）の声フォルダをエクスプローラーで開く。
rem 声フォルダはエンジンの外（VOICEVOX がエンジンを更新しても残る場所）にある。初回の起動前はまだない。
setlocal
set "DIR=%LOCALAPPDATA%\VoxCpm\voicevox-voices"
if defined VOXCPM_CACHE set "DIR=%VOXCPM_CACHE%\voicevox-voices"
if exist "%DIR%" goto open
echo 声フォルダがまだありません。VOICEVOX で VoxCPM2 エンジンを一度起動してください。
echo   "%DIR%"
pause
exit /b 1

:open
start "" explorer "%DIR%"
endlocal
