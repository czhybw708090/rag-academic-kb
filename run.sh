#!/usr/bin/env bash
# ============================================================
# 企业学术知识库 RAG 智能问答系统 — 一键启动脚本 (Mac/Linux)
# ============================================================
# 功能：检查环境 → 创建虚拟环境（可选）→ 安装依赖 → 配置 .env → 启动 Streamlit
# 用法：./run.sh
# ============================================================
set -e

# ---- 颜色输出 ----
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo -e "${CYAN}============================================${NC}"
echo -e "${CYAN}  企业学术知识库 RAG 智能问答系统${NC}"
echo -e "${CYAN}  Enterprise Academic KB · RAG Q&A System${NC}"
echo -e "${CYAN}============================================${NC}"
echo ""

# ---- 获取脚本所在目录（即项目根目录）----
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo -e "${GREEN}[✓]${NC} 工作目录: ${SCRIPT_DIR}"
echo ""

# ---- 1. 检查 Python ----
PYTHON=""
for candidate in python3 python; do
    if command -v "$candidate" &> /dev/null; then
        version=$("$candidate" --version 2>&1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
        major=$(echo "$version" | cut -d. -f1)
        minor=$(echo "$version" | cut -d. -f2)
        if [ "$major" -ge 3 ] && [ "$minor" -ge 10 ]; then
            PYTHON="$candidate"
            break
        fi
    fi
done

if [ -z "$PYTHON" ]; then
    echo -e "${RED}[✗] 未找到 Python ≥ 3.10，请先安装。${NC}"
    echo "     macOS:  brew install python@3.12"
    echo "     Ubuntu: sudo apt install python3.12 python3.12-venv"
    exit 1
fi
echo -e "${GREEN}[✓]${NC} Python: $($PYTHON --version)"

# ---- 2. 检查/创建虚拟环境 ----
VENV_DIR="$SCRIPT_DIR/venv"
if [ ! -d "$VENV_DIR" ]; then
    echo -e "${YELLOW}[ ]${NC} 创建虚拟环境..."
    $PYTHON -m venv "$VENV_DIR"
    echo -e "${GREEN}[✓]${NC} 虚拟环境已创建: $VENV_DIR"
else
    echo -e "${GREEN}[✓]${NC} 虚拟环境已存在: $VENV_DIR"
fi

# 激活虚拟环境
source "$VENV_DIR/bin/activate"
echo -e "${GREEN}[✓]${NC} 虚拟环境已激活"
echo ""

# ---- 3. 安装依赖 ----
echo -e "${YELLOW}[ ]${NC} 安装 Python 依赖..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo -e "${GREEN}[✓]${NC} 依赖安装完成"
echo ""

# ---- 4. 检查 .env 配置 ----
if [ ! -f "$SCRIPT_DIR/.env" ]; then
    echo -e "${YELLOW}[!]${NC} .env 文件不存在，从 .env.example 创建..."
    cp "$SCRIPT_DIR/.env.example" "$SCRIPT_DIR/.env"
    echo -e "${YELLOW}[!]${NC} 请编辑 .env 文件，填入 OPENAI_API_KEY 后重新运行。"
    echo ""
    echo -e "   ${CYAN}nano .env${NC}  或  ${CYAN}vim .env${NC}"
    echo ""
    exit 0
fi

# 快速检查 API Key 是否已填写
if grep -q 'OPENAI_API_KEY=$' "$SCRIPT_DIR/.env" 2>/dev/null; then
    echo -e "${YELLOW}[!]${NC} 警告: OPENAI_API_KEY 似乎为空，请编辑 .env 文件填入密钥。"
    echo ""
fi

echo -e "${GREEN}[✓]${NC} .env 配置文件已就绪"
echo ""

# ---- 5. 创建必要目录 ----
mkdir -p "$SCRIPT_DIR/data/raw"
mkdir -p "$SCRIPT_DIR/data/chroma_db"
echo -e "${GREEN}[✓]${NC} 数据目录已准备: data/raw/, data/chroma_db/"
echo ""

# ---- 6. 启动 Streamlit ----
echo -e "${CYAN}============================================${NC}"
echo -e "${CYAN}  正在启动 Streamlit 服务...${NC}"
echo -e "${CYAN}  浏览器将自动打开 http://localhost:8501${NC}"
echo -e "${CYAN}  按 Ctrl+C 停止服务${NC}"
echo -e "${CYAN}============================================${NC}"
echo ""

streamlit run app.py --server.headless true
