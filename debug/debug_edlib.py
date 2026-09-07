import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.edlib_alignment import align_window
from engine.edlib_traceback import parse_cigar
from engine.edlib_traceback import build_traceback



#DEBUG EDLIB

def edlib():

    print("="*80)
    print(" "*30 + "DEBUG EDLIB" +" "*30)
    print("="*80)

    segment = [
        "the",
        "quick",
        "brown",
        "fox",
        "135",
        "billion"
    ]

    master = [
        "a",
        "the",
        "quick",
        "brown",
        "fox",
        "jumped",
        "135_billion"
    ]

    result = align_window(
        segment,
        master,
    )

    print(result)
    print()
    print()


#DEBUG CIGAR
def debug_cigar():
    print("="*80)
    print(" "*30 + "DEBUG  CIGAR" +" "*30)
    print("="*80)

    print(parse_cigar("4="))
    print(parse_cigar("3=1X2I5="))


    print()
    print()


#DEBUG EDLIB TRACEBACK
def debug_edlib_traceback():

    print("="*80)
    print(" "*30 + "DEBUG EDLIB TRACEBACK" +" "*30)
    print("="*80)

    segment = [
        "the",
        "quick",
        "red",
        "fox",
    ]

    master = [
        "the",
        "quick",
        "brown",
        "fox",
        "jumped"
    ]

    alignment_result = align_window(segment, master)

    traceback = build_traceback(
        alignment_result,
        segment,
        master,
        candidate_start=0,
    )

    for step in traceback:

        print(
            step.operation,
            step.segment_index,
            step.master_index,
            step.segment_word,
            step.master_word,
        )

        print()
        print()


if __name__ == "__main__":
    edlib()
    debug_cigar()
    debug_edlib_traceback()

segment = ["the", "quick", "red", "fox"]
master = ["the", "quick", "brown", "fox"]

result = align_window(segment, master)

print(result)