#!/bin/bash

# Auto-formatting script for the RAG chatbot project
# This script automatically formats the Python codebase

set -e  # Exit on error

echo "🎨 Formatting Python code..."

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Helper functions
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_section() {
    echo -e "\n${YELLOW}=== $1 ===${NC}"
}

# Check if we're in the right directory
if [ ! -f "pyproject.toml" ]; then
    echo -e "${RED}✗ pyproject.toml not found. Please run this script from the project root.${NC}"
    exit 1
fi

# Install dev dependencies if needed
print_section "Installing dev dependencies"
uv sync --group dev
print_success "Dev dependencies installed"

# Run isort (import sorting)
print_section "Sorting imports with isort"
uv run isort backend/ main.py
print_success "Import sorting completed"

# Run Black (code formatting)
print_section "Formatting code with Black"
uv run black backend/ main.py
print_success "Code formatting completed"

print_section "Formatting completed"
echo "✨ Your code has been automatically formatted!"
echo "💡 Run './scripts/quality.sh' to check for any remaining issues."