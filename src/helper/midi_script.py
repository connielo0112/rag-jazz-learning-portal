import os
import json
import re
import pretty_midi
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

MIDI_DIR = "data/midi"
OUTPUT_FILE = os.path.join(MIDI_DIR, "midi_meta.json")


# Utility helpers
def safe_str(obj):
    """Convert any object to string safely."""
    try:
        return str(obj)
    except Exception:
        return "Unknown"


def clean_instruments(instr_list):
    """
    Clean and normalize instrument names from MIDI file.
    Removes metadata noise like emails, URLs, or text decorations.
    """
    cleaned = []
    for name in instr_list:
        if not name:
            continue

        name = name.strip()

        # Remove URLs, email addresses, and decorative symbols
        if re.search(r"http|www\.|@|~|\.com", name.lower()):
            continue
        if re.match(r"^\*{2,}|^-{2,}", name):
            continue

        # Remove text-only annotations (By, Track, Sequence)
        if re.search(r"by |track|sequence|version|devian", name.lower()):
            continue

        # Collapse multiple spaces
        name = re.sub(r"\s+", " ", name)

        # Keep only alphanumeric or simple characters
        name = re.sub(r"[^A-Za-z0-9 \-/()]", "", name).strip()

        # Skip empty or redundant
        if len(name) < 2:
            continue

        cleaned.append(name)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for n in cleaned:
        if n.lower() not in seen:
            unique.append(n)
            seen.add(n.lower())

    return unique


def infer_composer(filename):
    """
    Infer composer name from filename using known jazz composers or patterns.
    """
    lower = filename.lower()
    known_composers = {
        "miles": "Miles Davis",
        "coltrane": "John Coltrane",
        "ellington": "Duke Ellington",
        "monk": "Thelonious Monk",
        "mingus": "Charles Mingus",
        "hancock": "Herbie Hancock",
        "corea": "Chick Corea",
        "jobim": "Antonio Carlos Jobim",
        "getz": "Stan Getz",
        "basie": "Count Basie",
        "goodman": "Benny Goodman",
        "parker": "Charlie Parker",
        "petrucciani": "Michel Petrucciani",
        "brubeck": "Dave Brubeck"
    }

    for key, full in known_composers.items():
        if key in lower:
            return full

    # If no known match, try parsing between hyphens
    parts = re.split(r"[-_]", filename)
    for p in parts:
        if len(p) > 2 and p[0].isupper() and any(ch.islower() for ch in p):
            return p.strip().title()

    return "Unknown"


def infer_style(filename, instruments):
    """
    Infer musical style using filename and instruments.
    Only uses grounded indicators (not arbitrary guesses).
    """
    name = filename.lower()
    instr_str = " ".join(instruments).lower()

    # Filename-based hints
    if "bossa" in name or "jobim" in name:
        return "Bossa Nova"
    if "rag" in name or "ragtime" in name:
        return "Ragtime"
    if "blues" in name:
        return "Blues"
    if "samba" in name:
        return "Samba"
    if "swing" in name or "basie" in name:
        return "Swing"
    if "bebop" in name or "bop" in name:
        return "Bebop"
    if "fusion" in name or "corea" in name or "electric" in instr_str:
        return "Fusion"
    if "latin" in name:
        return "Latin Jazz"

    # Instrument-based hints
    if "sax" in instr_str and "trumpet" in instr_str:
        return "Bebop"
    if "organ" in instr_str:
        return "Soul Jazz"
    if "piano" in instr_str and "bass" in instr_str and "drum" in instr_str:
        return "Trio Jazz"
    if "vibraphone" in instr_str or "marimba" in instr_str:
        return "Cool Jazz"

    return "Jazz"


def analyze_midi(midi_path):
    """
    Extract metadata from MIDI file:
    tempo, duration, instruments, inferred style and composer.
    """
    try:
        midi = pretty_midi.PrettyMIDI(midi_path)

        # Tempo
        _, tempi = midi.get_tempo_changes()
        avg_tempo = float(tempi.mean()) if len(tempi) > 0 else 120.0

        # Instruments
        instruments = []
        for inst in midi.instruments:
            if inst.name:
                instruments.append(safe_str(inst.name))
            else:
                try:
                    prog_name = pretty_midi.program_to_instrument_name(inst.program)
                    instruments.append(prog_name)
                except Exception:
                    instruments.append("Unknown Instrument")

        instruments = clean_instruments(instruments)

        duration = round(midi.get_end_time(), 1)
        filename = os.path.basename(midi_path)
        title = os.path.splitext(filename)[0].replace("_", " ").title()

        composer = infer_composer(filename)
        style = infer_style(filename, instruments)

        return {
            "filename": filename,
            "title": title,
            "composer": composer,
            "style": style,
            "tempo": round(avg_tempo, 2),
            "duration_sec": duration,
            "instruments": instruments
        }

    except Exception as e:
        print(f"Skipped {os.path.basename(midi_path)}: {e}")
        return None



# Main
def main():
    midi_files = [f for f in os.listdir(MIDI_DIR) if f.lower().endswith(".mid")]
    if not midi_files:
        print("No MIDI files found in data/midi/")
        return

    metadata = []
    for fname in midi_files:
        path = os.path.join(MIDI_DIR, fname)
        meta = analyze_midi(path)
        if meta:
            metadata.append(meta)

    if metadata:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"Generated {OUTPUT_FILE} with {len(metadata)} entries.")
    else:
        print("No valid MIDI metadata extracted.")


if __name__ == "__main__":
    main()
