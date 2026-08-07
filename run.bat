@echo off
REM ============================================================
REM 企业学术知识库 RAG 智能问答系统 — 一键启动脚本 (Windows)
REM ============================================================
REM 功能：检查环境 → 创建虚拟环境（可选）→ 安装依赖 → 配置 .env → 启动 Streamlit
REM 用法：双击 run.bat 或在命令行运行
REM ============================================================
setlocal enabledelayedexpansion

echo ============================================
echo   企业学术知识库 RAG 智能问答系统
echo   Enterprise Academic KB - RAG Q&A System
echo ============================================
echo.

REM ---- 获取脚本所在目录 ----
cd /d "%~dp0"
echo [√] 工作目录: %cd%
echo.

REM ---- 1. 检查 Python ----
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [×] 未找到 Python，请先安装 Python ≥ 3.10
    echo     下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo [√] Python: %PYVER%

REM ---- 2. 检查/创建虚拟环境 ----
if not exist "venv\" (
    echo [ ] 创建虚拟环境...
    python -m venv venv
    echo [√] 虚拟环境已创建
) else (
    echo [√] 虚拟环境已存在
)

REM ---- 激活虚拟环境 ----
call venv\Scripts\activate.bat
echo [√] 虚拟环境已激活
echo.

REM ---- 3. 安装依赖 ----
echo [ ] 安装 Python 依赖...
python -m pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo [√] 依赖安装完成
echo.

REM ---- 4. 检查 .env 配置 ----
if not exist ".env" (
    echo [!] .env 文件不存在，从 .env.example 创建...
    copy .env.example .env >nul
    echo [!] 请编辑 .env 文件，填入 OPENAI_API_KEY 后重新运行。
    echo.
    echo     记事本打开: notepad .env
    echo.
    pause
    exit /b 0
)

echo [√] .env 配置文件已就绪
echo.

REM ---- 5. 创建必要目录 ----
if not exist "data\raw\" mkdir data\raw
if not exist "data\chroma_db\" mkdir data\chroma_db
echo [√] 数据目录已准备
echo.

REM ---- 6. 启动 Streamlit ----
echo ============================================
echo   正在启动 Streamlit 服务...
echo   浏览器将自动打开 http://localhost:8501
echo   按 Ctrl+C 停止服务
echo ============================================
echo.

streamlit run app.py --server.headless true

pause
