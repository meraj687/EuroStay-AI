"""Sign in to Hugging Face on this computer by pasting a token (no arrow-key menu).

    .venv\\Scripts\\python.exe deploy\\hf_login.py

The token is read with getpass (nothing is shown while you paste) and stored by
huggingface_hub in its usual place (~/.cache/huggingface/token). Create a token
with WRITE access at https://huggingface.co/settings/tokens
"""
import getpass

from huggingface_hub import HfApi, login


def main() -> None:
    print("Create a token with WRITE access at https://huggingface.co/settings/tokens")
    token = getpass.getpass("Paste your Hugging Face token (it stays hidden), then press Enter: ").strip()
    if not token.startswith("hf_"):
        raise SystemExit("That doesn't look like a Hugging Face token (they start with 'hf_'). Nothing was saved.")
    login(token=token, add_to_git_credential=False)
    print("Signed in on this computer as:", HfApi().whoami()["name"])


if __name__ == "__main__":
    main()
