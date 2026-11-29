"""Ask for the cloud keys without showing them and save them to voice/.env.  Run:  python3 set_keys.py"""
import getpass
import os
from pathlib import Path

ENV = Path(__file__).resolve().parent / ".env"


def save(values: dict[str, str], path: Path = ENV) -> None:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for name, value in values.items():
        row = f"{name}={value}"
        for i, line in enumerate(lines):
            if line.startswith(f"{name}="):
                lines[i] = row
                break
        else:
            lines.append(row)
    path.touch(mode=0o600, exist_ok=True)
    os.chmod(path, 0o600)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Paste each key and press Enter. Nothing is shown while you paste. Press Enter alone to skip.")
    values = {}
    for name, label in (("OPENAI_API_KEY", "OpenAI"), ("ELEVENLABS_API_KEY", "ElevenLabs")):
        value = getpass.getpass(f"{label} key: ").strip().strip("\"'")
        if "=" in value:                       # pasted as NAME=key
            value = value.split("=", 1)[1].strip()
        half = len(value) // 2
        if half and value[:half] == value[half:]:
            print("  That was pasted twice; keeping one copy.")
            value = value[:half]
        if value:
            values[name] = value
    save(values)
    print(f"Saved {len(values)} key(s) to {ENV.name}.")


if __name__ == "__main__":
    main()
