@echo off
chcp 65001 >nul
call conda activate lip
cd /d "C:\Users\Ghily\Desktop\新建文件夹"
python dog_pred_tcp_server.py
pause
