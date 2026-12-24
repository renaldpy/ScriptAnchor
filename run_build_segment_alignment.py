import json
import sys

from pipeline.build_segment_alignment import realign_recordings

recording_files = set(json.loads(sys.argv[1])) if len(sys.argv) > 1 else None
realign_recordings(recording_files)
