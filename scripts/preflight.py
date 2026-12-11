"""Environment pre-flight check (Group 125, Variant V18) — run before the final experiments.

Checks Python, installed packages, GPU presence and outbound connectivity to the LLM providers,
then prints the configurations that will work on this machine.
"""
from __future__ import annotations

import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone


def check_url_host(host: str, port: int = 443, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def main() -> None:
    print("=" * 72)
    print("ENVIRONMENT PRE-FLIGHT CHECK — ServiceMate V18 (Group 125)")
    print("=" * 72)
    print(f"Host:     {socket.gethostname()}  |  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"Python:   {sys.version.split()[0]} ({platform.platform()})")

    # 1. GPU check
    has_gpu = False
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                text=True,
            ).strip()
            print(f"GPU:      {out}")
            has_gpu = True
        except Exception as exc:
            print(f"GPU:      nvidia-smi failed ({exc})")
    else:
        print("GPU:      No NVIDIA GPU detected on this machine.")

    # 2. Installed packages check
    print("\nPackage Status:")
    missing: list[str] = []
    for pkg in ["pydantic", "dotenv", "openai", "tiktoken", "rich", "matplotlib", "pandas", "streamlit", "torch", "transformers", "bitsandbytes"]:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]   {pkg:14s} {ver}")
        except ImportError:
            missing.append(pkg)
            print(f"  [MISS] {pkg:14s} (install via pip if needed)")

    # 3. Network connectivity check
    print("\nOutbound Connectivity Check:")
    hosts = {
        "PyPI (pip)": "pypi.org",
        "Groq API (Free Tier)": "api.groq.com",
        "Gemini API (Free Tier)": "generativelanguage.googleapis.com",
        "OpenAI API": "api.openai.com",
        "HuggingFace Hub": "huggingface.co",
    }
    reach = {}
    for label, host in hosts.items():
        ok = check_url_host(host)
        reach[label] = ok
        print(f"  [{'OPEN' if ok else 'BLOCKED'}] {label:28s} ({host})")

    # 4. Configurations whose checks passed above
    print("\n" + "-" * 72)
    print("CONFIGURATIONS WHOSE CHECKS PASSED ABOVE (an option is omitted when its endpoint is BLOCKED or no GPU is present):")
    if reach.get("Gemini API (Free Tier)"):
        print("  OPTION A (RECOMMENDED — ~$0.50 per full run on a paid Tier 1 AI Studio key):")
        print("    SERVICEMATE_PROVIDER=gemini")
        print("    SERVICEMATE_MODEL_PRIMARY=gemini-3.8-flash")
        print("    SERVICEMATE_MODEL_SECONDARY=gemini-3.5-flash-lite")
        print("    GEMINI_REASONING_EFFORT=low")
        print("    -> Free tier daily caps are too small for the ~300-call suite; enable billing first.")
    if reach.get("Groq API (Free Tier)"):
        print("  OPTION B (~$0.10 paid; free tier is 1,000 req/day & 200K tokens/day per model):")
        print("    SERVICEMATE_PROVIDER=groq")
        print("    SERVICEMATE_MODEL_PRIMARY=openai/gpt-oss-120b")
        print("    SERVICEMATE_MODEL_SECONDARY=openai/gpt-oss-20b")
        print("    (llama-3.3-70b-versatile / llama-3.1-8b-instant were retired by Groq on 2026-08-16)")
    if has_gpu and reach.get("HuggingFace Hub"):
        print("  OPTION C ($0 API cost — local inference on this machine's GPU):")
        print("    SERVICEMATE_PROVIDER=huggingface")
        print("    SERVICEMATE_MODEL_PRIMARY=Qwen/Qwen2.5-14B-Instruct")
        print("    SERVICEMATE_MODEL_SECONDARY=Qwen/Qwen2.5-7B-Instruct")
        print("    HF_LOAD_IN_4BIT=true")
        print("    -> No external API key needed; GPU usage is visible in nvidia-smi for the report screenshots.")
    missing_core = [m for m in ("pydantic", "dotenv", "openai", "tiktoken", "streamlit") if m in missing]
    if missing_core:
        print(f"  Core packages still missing ({', '.join(missing_core)}): run  pip install -r requirements.txt  before any option.")
    if not any(reach.values()):
        print("  Outbound internet appears blocked in this sandbox/pod.")
        print("  Check whether Ollama/vLLM or cached HuggingFace models exist on this machine,")
        print("  or run offline unit tests with `--provider mock`.")
    print("=" * 72)


if __name__ == "__main__":
    main()
