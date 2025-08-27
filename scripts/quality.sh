#!/bin/bash

# Quality check script for the RAG chatbot project
# This script runs code quality tools on the Python codebase

set -e  # Exit on error

echo "🔍 Running code quality checks..."

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Helper functions
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_section() {
    echo -e "\n${YELLOW}=== $1 ===${NC}"
}

# Check if we're in the right directory
if [ ! -f "pyproject.toml" ]; then
    print_error "pyproject.toml not found. Please run this script from the project root."
    exit 1
fi

# Install dev dependencies if needed
print_section "Installing dev dependencies"
uv sync --group dev
print_success "Dev dependencies installed"

# Run isort (import sorting)
print_section "Checking import sorting with isort"
if uv run isort --check-only --diff backend/ main.py; then
    print_success "Import sorting is correct"
else
    print_warning "Import sorting issues found. Run 'uv run isort backend/ main.py' to fix."
fi

# Run Black (code formatting)
print_section "Checking code formatting with Black"
if uv run black --check backend/ main.py; then
    print_success "Code formatting is correct"
else
    print_warning "Code formatting issues found. Run 'uv run black backend/ main.py' to fix."
fi

# Run flake8 (linting)
print_section "Running linting with flake8"
if uv run flake8 backend/ main.py; then
    print_success "No linting issues found"
else
    print_error "Linting issues found. Please fix the issues above."
fi

# Run mypy (type checking)
print_section "Running type checking with mypy"
if uv run mypy backend/ main.py; then
    print_success "No type checking issues found"
else
    print_error "Type checking issues found. Please fix the issues above."
fi

# Run tests if they exist
print_section "Running tests"
if [ -d "backend/tests" ]; then
    if uv run pytest backend/tests/ -v; then
        print_success "All tests passed"
    else
        print_error "Some tests failed. Please fix the failing tests."
    fi
else
    print_warning "No tests found in backend/tests/"
fi

print_section "Quality checks completed"
echo "✨ All quality checks have been run. Please address any issues found above."