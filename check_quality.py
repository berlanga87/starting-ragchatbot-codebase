#!/usr/bin/env python3
"""Simple script to run code quality checks."""

import subprocess
import sys
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return True if successful."""
    print(f"\n🔍 {description}...")
    try:
        result = subprocess.run(command.split(), capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} passed")
            return True
        else:
            print(f"❌ {description} failed:")
            print(result.stdout)
            if result.stderr:
                print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ {description} failed with exception: {e}")
        return False


def main():
    """Main function to run quality checks."""
    print("🔍 Running code quality checks...")
    
    # Check if we're in the project root
    if not Path("pyproject.toml").exists():
        print("❌ pyproject.toml not found. Please run from project root.")
        sys.exit(1)
    
    checks = [
        ("uv run isort --check-only backend/ main.py", "Import sorting check"),
        ("uv run black --check backend/ main.py", "Code formatting check"),
        ("uv run flake8 backend/ main.py", "Linting check"),
    ]
    
    all_passed = True
    
    for command, description in checks:
        if not run_command(command, description):
            all_passed = False
    
    # Try to run tests if they exist
    if Path("backend/tests").exists():
        if not run_command("uv run pytest backend/tests/ -v", "Running tests"):
            all_passed = False
    else:
        print("\n⚠️  No tests found in backend/tests/")
    
    if all_passed:
        print("\n✨ All quality checks passed!")
    else:
        print("\n❌ Some quality checks failed. Please fix the issues above.")
        print("💡 Run 'python format_code.py' to auto-fix formatting issues.")
        sys.exit(1)


if __name__ == "__main__":
    main()