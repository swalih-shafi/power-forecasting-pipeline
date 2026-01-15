"""
Helper script to create .env file.

Run this once after cloning to set up your environment.
"""
import os
from pathlib import Path

ENV_FILE = Path(__file__).parent / ".env"
ENV_TEMPLATE = """# ENTSO-E Transparency Platform API key
ENTSOE_API_KEY={entsoe_key}

# OpenAI API key (for LLM commentary)
OPENAI_API_KEY={openai_key}
"""

def setup_env():
    if ENV_FILE.exists():
        print(f".env file already exists at {ENV_FILE}")
        overwrite = input("Overwrite? (y/n): ").strip().lower()
        if overwrite != "y":
            print("Aborted.")
            return
    
    print("Setting up .env file...")
    print()
    
    entsoe_key = input("Enter your ENTSO-E API key: ").strip()
    openai_key = input("Enter your OpenAI API key (or press Enter to skip): ").strip()
    
    content = ENV_TEMPLATE.format(
        entsoe_key=entsoe_key,
        openai_key=openai_key,
    )
    
    with open(ENV_FILE, "w") as f:
        f.write(content)
    
    print()
    print(f"Created .env file at {ENV_FILE}")
    print("You can now run: python run.py")


if __name__ == "__main__":
    setup_env()

