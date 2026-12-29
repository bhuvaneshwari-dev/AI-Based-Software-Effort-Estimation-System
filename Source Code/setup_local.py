"""Prepare a local installation without replacing credentials or existing notes."""
from pathlib import Path
from secrets import token_hex

ROOT = Path(__file__).resolve().parent


def main():
    env = ROOT / ".env"
    if not env.exists():
        template = (ROOT / ".env.example").read_text(encoding="utf-8")
        with env.open("x", encoding="utf-8") as file:
            file.write(template.replace("FLASK_SECRET_KEY=", "FLASK_SECRET_KEY=" + token_hex(32), 1))
        print("Created local .env")
    else:
        print("Preserved existing .env. Check that FLASK_SECRET_KEY is set.")
    from ai.ingest import main as ingest
    from ai.rag import INDEX
    notes = [] if (INDEX / "chroma.sqlite3").exists() else [ROOT / "knowledge" / "guide.md"]
    ingest(notes)
    print("Ready. Start the application with python app.py")


if __name__ == "__main__":
    main()
