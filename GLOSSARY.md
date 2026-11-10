# Glossary

Domain terms for the master-script alignment and timeline export work.

**Recording**: One physical audio file from `RECORDINGS/`, read out of order against the master script. Recording files are never modified: they keep their original format and are only referenced, never rewritten, trimmed or transcoded.

**Master script**: The single reference text (`Narration/master_script.txt`) that every recording is matched against.

**Master-script position**: Where in the master script a recording's matched text falls. A recording has one position per matched stretch of script text.

**Whole-recording placement**: Putting an entire recording on the timeline, start to finish. A recording is never cut into its segments on the timeline.

**Speaking rate**: The one global pace, in words per second, that converts a master-script word position into seconds on the timeline. It is measured from the recordings' own word timings, because no reference narration exists.

**Unmatched recording**: A recording with no usable master-script match. It cannot be placed by script position, so it is reported and laid out on one shared extra track after the placed recordings.

**Timeline**: The output sequence that recordings are placed onto, exported to editing software.

**Track**: One lane of the timeline. Each track holds recordings that do not overlap each other in time.

**Overlap**: Two placed recordings whose spans on the timeline intersect. Overlapping recordings must sit on different tracks.

**Timeline export**: Writing the timeline to an editing-software interchange file (OpenTimelineIO first, targeting DaVinci Resolve, Premiere Pro and other editors).
