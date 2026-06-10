#!/bin/bash
# Quick start script for RAG Chatbot System
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# Color helpers
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}==============================${NC}"
echo -e "${GREEN} RAG Chatbot - Quick Start${NC}"
echo -e "${GREEN}==============================${NC}"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: python3 not found${NC}"
    exit 1
fi
echo -e "${GREEN}✓${NC} Python $(python3 --version)"

# Create virtual environment if needed
if [ ! -d "$PROJECT_DIR/venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$PROJECT_DIR/venv"
fi

# Activate venv
source "$PROJECT_DIR/venv/bin/activate"

# Install dependencies if needed
if [ ! -f "$PROJECT_DIR/venv/.installed" ]; then
    echo "Installing dependencies..."
    pip install -q -r "$PROJECT_DIR/requirements.txt"
    touch "$PROJECT_DIR/venv/.installed"
    echo -e "${GREEN}✓${NC} Dependencies installed"
fi

# Run setup (generate sample docs + ingest)
echo ""
echo -e "${YELLOW}Step 1: Generating sample documents and ingesting...${NC}"
python3 "$PROJECT_DIR/main.py" setup

echo ""
echo -e "${GREEN}==============================${NC}"
echo -e "${GREEN} Setup Complete!${NC}"
echo -e "${GREEN}==============================${NC}"
echo ""
echo "Available commands:"
echo "  python main.py ask 'your question'    Ask a question"
echo "  python main.py chat                   Interactive chat"
echo "  python main.py webui                  Launch web interface"
echo "  python main.py evaluate               Run evaluation"
echo "  python main.py tune                   Auto-tune parameters"
echo ""
echo "Quick start:"
echo "  python main.py ask 'What is artificial intelligence?'"
echo ""