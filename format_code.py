#!/usr/bin/env python3
"""Simple script to format Python code using isort and black."""

import subprocess
import sys
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return True if successful."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command.split(), capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} completed")
            if result.stdout.strip():
                print(result.stdout)
            return True
        else:
            print(f"❌ {description} failed:")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ {description} failed with exception: {e}")
        return False


def main():
    """Main function to format code."""
    print("🎨 Formatting Python code...")
    
    # Check if we're in the project root
    if not Path("pyproject.toml").exists():
        print("❌ pyproject.toml not found. Please run from project root.")
        sys.exit(1)
    
    # Format imports
    success1 = run_command("uv run isort backend/ main.py", "Sorting imports")
    
    # Format code
    success2 = run_command("uv run black backend/ main.py", "Formatting code")
    
    if success1 and success2:
        print("\n✨ Code formatting completed successfully!")
    else:
        print("\n⚠️  Some formatting steps failed. Please check the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()