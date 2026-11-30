#!/usr/bin/env python3
"""Dump rendered prompts to a golden fixture (byte-exact regression baseline).

Run from miurba-generator/:  python tools/dump_prompt_golden.py [-h] [out.json]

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

from src.prompts import build_generation_prompt, build_validation_prompt  # noqa: E402

COMMUNITY = {"name": "Urbanización El Roble", "type": "urbanizacion", "num_viviendas": 24,
             "year": 1998, "has_elevator": True, "has_pool": True, "has_garage": False,
             "id": "C001"}

P1 = {"category": "fontanería", "subcategory": "fugas", "location_zone": "portal",
      "location_detail": "hall de entrada", "urgency": "media",
      "affected_elements": [{"principal": "tubería", "subcategory": "vertical"}],
      "risks": ["ninguno"]}

P2 = {"category": "cubierta", "subcategory": "goteras", "location_zone": "exterior",
      "location_detail": "cubierta", "urgency": "alta",
      "affected_elements": [{"principal": "cubierta", "subcategory": "teja"},
                            {"principal": "muro", "subcategory": "cortafuegos"}],
      "risks": ["estructural", "inundación"]}

PERSONA = {"profile": "Inquilino transeúnte", "style": "mensajes cortos y directos"}
MODIFIER = {"description": "Escribe con prisa", "style_override": "frases telegráficas"}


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
        "generation_simple": build_generation_prompt("Q0001", [P1], COMMUNITY),
        "generation_multi": build_generation_prompt("Q0002", [P1, P2], COMMUNITY,
                                                    persona=PERSONA, modifier=MODIFIER),
        "validation": build_validation_prompt("Texto de prueba de la queja.", [P1, P2]),
    }

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"golden escrito en {path} ({len(out)} prompts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
