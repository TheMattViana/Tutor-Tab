"""TutorTab: grounding spoken fingering instructions in guitar tutorial videos."""

# Standard tuning, string 1 = high E ... string 6 = low E (MIDI numbers)
OPEN_STRING_MIDI = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}


def fret_to_midi(string: int, fret: int) -> int:
    """Pitch implied by a string/fret position in standard tuning."""
    return OPEN_STRING_MIDI[string] + fret
