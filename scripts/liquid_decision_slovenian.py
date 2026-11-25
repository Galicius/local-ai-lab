#!/usr/bin/env python3
"""Check Slovenian text, screenshots, and FLEURS speech on local decision models."""

import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
import wave

from liquid_decision_demo import ROOT, choice, data_url, run


FLEURS = ROOT / "data/fleurs"
TICKETS = (
    ("duplicate", "Kartico ste mi bremenili dvakrat. Prosim, vrnite mi denar za drugo plačilo.",
     "Kaj želi stranka?", ("Vračilo denarja", "Nov račun", "Spremembo naslova"), "a"),
    ("parcel", "Piše, da je bil paket dostavljen, vendar ga nismo prejeli. Vračila ne želim.",
     "Ali stranka izrecno želi vračilo denarja?", ("Da", "Ne"), "b"),
    ("hours", "V četrtek je poslovalnica odprta do 18. ure, v petek pa do 15. ure.",
     "Kdaj se poslovalnica zapre v petek?", ("Ob 18. uri", "Ob 12. uri", "Ob 15. uri"), "c"),
    ("access", "Po posodobitvi se aplikacija ob prijavi zapre. Geslo deluje na spletni strani.",
     "Kje se pojavi težava?", ("V aplikaciji", "Na spletni strani", "V poštnem predalu"), "a"),
)

# The fixed clip IDs are from the official Slovenian FLEURS test split.
SPEECH = (
    ("3773262897644331212.wav", "Iz česa je sestavljeno površje Meseca?",
     ("Iz ledu in snega", "Iz kamnov in prahu", "Iz peska in soli"), "b"),
    ("12559365310566081918.wav", "Kakšne škornje nosi večina jahačev?",
     ("Brez pete in s širokim podplatom", "Z grobim, širokim podplatom",
      "S peto in gladkim, dokaj ozkim podplatom"), "c"),
    ("16533738099815891388.wav", "Ob kateri uri so gasilci ukrotili požar?",
     ("Ob 23.35", "Ob 22.35", "Ob 23.25"), "a"),
    ("1782792111997587379.wav", "Ali je dokument zemljevid zaklada?",
     ("Da", "Ne"), "b"),
    ("10208729998207811953.wav", "Proti kateri državi so se po osvoboditvi juga Francije usmerile sile?",
     ("Proti Španiji", "Proti Italiji", "Proti Nemčiji"), "c"),
    ("12519297686709884068.wav", "Kakšne barve je dim iz tovarne?",
     ("Bel", "Črn", "Siv"), "a"),
)

LANGUAGE = choice(
    "What language is spoken in the audio?",
    a="Croatian", b="Slovenian (Slovene)", c="Slovak", d="English", e="Other",
)


def screenshot(message):
    return subprocess.check_output([
        "magick", "-background", "#ffffff", "-fill", "#182230",
        "-font", "DejaVu-Sans", "-pointsize", "35", "-size", "820x",
        f"caption:{message}", "-bordercolor", "#ffffff", "-border", "36x30", "png:-",
    ])


def audio_clip(clip):
    pcm = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(FLEURS / "sl_test/test" / clip),
        "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1",
    ])
    audio = io.BytesIO()
    with wave.open(audio, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)
    return audio.getvalue()


def cases(model):
    with (FLEURS / "data/sl_si/test.tsv").open(encoding="utf-8", newline="") as source:
        transcripts = {
            row[1]: row[2] for row in csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE)
        }
    states = list(TICKETS)
    states.extend(
        (Path(clip).stem, transcripts[clip], instructions, options, expected)
        for clip, instructions, options, expected in SPEECH
    )
    for label, message, instructions, options, expected in states:
        # Use the same wording when the input is a recording, transcript, or image.
        question = {"detail": choice(instructions, **dict(zip("abc", options)))}
        yield f"text | {label} | {expected}", {"state": message, "questions": question}
        yield f"image | {label} | {expected}", {
            "state": "Preberi priloženo sliko.",
            "files": [data_url("image/png", screenshot(message))],
            "questions": question,
        }

    if model == "vision":
        return

    for clip, instructions, options, expected in SPEECH:
        yield f"audio | {Path(clip).stem} | {expected}", {
            "state": "Audio recording.",
            "files": [data_url("audio/wav", audio_clip(clip))],
            "questions": {
                "detail": choice(instructions, **dict(zip("abc", options))),
                "language": LANGUAGE,
            },
        }
    yield "control | English speech | d", {
        "state": "Audio recording.",
        "files": [data_url("audio/wav", (ROOT / "data/liquid-decision/jfk.wav").read_bytes())],
        "questions": {"language": LANGUAGE},
    }


def run_ollama():
    name = "d1-omni:600m"
    local_http = build_opener(ProxyHandler({}))
    print(f"\n{name} on Ollama", flush=True)
    for title, payload in cases("omni"):
        files = payload.pop("files", [])
        payload.update(model=name, keep_alive="30s")
        if files:
            payload["images"] = [file.split(",", 1)[1] for file in files]
        request = Request(
            "http://127.0.0.1:11434/v1/systemone",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        print(f"\n{title}\n{payload['state']}", flush=True)
        try:
            with local_http.open(request, timeout=60) as response:
                body = json.load(response)
        except HTTPError as error:
            body = {"model": name, "http_status": error.code, "error": error.read().decode()}
        print(json.dumps(body, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama", action="store_true")
    args = parser.parse_args()
    if args.ollama:
        run_ollama()
    else:
        for model in ("omni", "vision"):
            run(model, "hip", 0, cases=cases)
