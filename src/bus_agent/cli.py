"""Commands: setup, serve, chat and test-calls. Run `bus-agent --help`."""

import argparse
import logging
import sys
import urllib.request
import uuid
from datetime import datetime

from .config import Settings, load_settings
from .db import Database
from .rules import TIMEZONE

AGENT_VOICE = "en_US-ljspeech-medium"
CALLER_VOICE = "en_GB-alba-medium"  # only used by the test caller
HUB = "https://huggingface.co"
WHISPER_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")


def _downloads(settings: Settings) -> dict:
    files = {
        settings.whisper_dir / name: f"{HUB}/Systran/faster-whisper-base.en/resolve/main/{name}"
        for name in WHISPER_FILES
    }
    for voice in (AGENT_VOICE, CALLER_VOICE):
        locale, speaker, quality = voice.split("-")
        base = f"{HUB}/rhasspy/piper-voices/resolve/main/en/{locale}/{speaker}/{quality}/{voice}"
        files[settings.voice_file(voice)] = f"{base}.onnx"
        files[settings.voice_file(voice).with_suffix(".onnx.json")] = f"{base}.onnx.json"
    return files


def setup(args, settings: Settings) -> int:
    for path, url in _downloads(settings).items():
        if path.exists():
            continue
        print(f"Downloading {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(path)
    db = Database(settings.database_url)
    db.create_schema()
    db.reset_demo_data(datetime.now(TIMEZONE))
    print("Ready: speech models are here and the demo customers are in the database.")
    return 0


def _language_model(settings: Settings):
    from .llm import LanguageModel

    return LanguageModel(settings.llm_base_url, settings.llm_api_key, settings.llm_model)


def serve(args, settings: Settings) -> int:
    import uvicorn

    from .server import Services, create_app
    from .speech import Transcriber, Voice

    services = Services(
        db=Database(settings.database_url),
        model=_language_model(settings),
        transcribe=Transcriber(settings.whisper_dir),
        speak=Voice(settings.voice_file(AGENT_VOICE)),
    )
    uvicorn.run(create_app(settings, services), host=args.host, port=args.port)
    return 0


def chat(args, settings: Settings) -> int:
    """The same conversation, typed instead of spoken."""
    from .conversation import After, Conversation

    conversation = Conversation(
        Database(settings.database_url),
        _language_model(settings),
        f"chat-{uuid.uuid4().hex[:12]}",
        args.phone,
        lambda: datetime.now(TIMEZONE),
    )
    reply = conversation.greet()
    print(f"Agent: {reply.text}")
    while reply.after is After.LISTEN:
        try:
            text = input("You:   ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text:
            reply = conversation.hear(text)
            print(f"Agent: {reply.text}")
    conversation.finish()
    return 0


def test_calls(args, settings: Settings) -> int:
    from .scenarios import run_all
    from .speech import Voice

    return run_all(args.url, args.only, settings, Voice(settings.voice_file(CALLER_VOICE)))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="bus-agent", description=__doc__)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("setup", help="download speech models and load demo data")
    command.set_defaults(run=setup)

    command = commands.add_parser("serve", help="start the phone server")
    command.add_argument("--host", default="127.0.0.1")
    command.add_argument("--port", type=int, default=8020)
    command.set_defaults(run=serve)

    command = commands.add_parser("chat", help="type to the agent instead of calling")
    command.add_argument("--phone", default="+919000000001", help="number you are calling from")
    command.set_defaults(run=chat)

    command = commands.add_parser("test-calls", help="phone the running server with spoken calls")
    command.add_argument("--url", default="http://127.0.0.1:8020")
    command.add_argument("--only", nargs="*", default=[], help="names of scenarios to run")
    command.set_defaults(run=test_calls)

    args = parser.parse_args(argv)
    return args.run(args, load_settings())


if __name__ == "__main__":
    sys.exit(main())
