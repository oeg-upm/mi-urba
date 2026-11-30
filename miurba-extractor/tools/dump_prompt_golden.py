#!/usr/bin/env python3
"""Dump rendered extractor prompts to a golden fixture (byte-exact baseline).

Run from miurba-extractor/:  python tools/dump_prompt_golden.py [-h] [out.json]

No hace ninguna llamada de red: solo renderiza plantillas. Como la resolución
del config es fail-fast contra las variables del endpoint, el script define
valores placeholder si no están en el entorno.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# El config exige las variables del endpoint al resolverse, aunque este script
# no invoque el modelo. Placeholders para poder renderizar sin .env.
for _var, _placeholder in (
    ("OPENAI_API_ENDPOINT", "http://127.0.0.1:9/v1"),
    ("OPENAI_API_MODEL", "placeholder-model"),
    ("OPENAI_API_KEY", "placeholder-key"),
):
    os.environ.setdefault(_var, _placeholder)

from src.prompts import build_extraction_prompt  # noqa: E402

COMPLAINT = {"id": "Q0001",
             "user_text": "En el portal hay una fuga de agua en la tubería vertical."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "out",
        nargs="?",
        default=str(ROOT / "tests/fixtures/prompt_golden.json"),
        help="fichero de salida (por defecto, el fixture versionado)",
    )
    args = parser.parse_args()

    out = {
        "extraction_text_only": build_extraction_prompt(COMPLAINT),
    }

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"golden escrito en {path} ({len(out)} prompts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
