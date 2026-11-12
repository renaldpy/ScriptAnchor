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

**Evidence**: What the matcher found for one recording: its placement status (`placed` or `unknown`), the master-script words it covers (first and last word), the matched words that may anchor it, ignored stray segments and, when undecided, its tied candidate spans. A person's decision replaces it entirely.

**Take**: A recording that shares at least one matched master-script word with an already placed recording. It is aligned so that the shared word is spoken at the same moment in both, and it stacks on another track.

**Stacked takes**: Two or more placed takes whose script ranges and timeline spans both overlap, shown on separate tracks. The report marks the likely best take of each stack by confidence; the mark is informational and moves no clip.

**Join**: A recording that shares no matched word with any placed recording. It follows its predecessor, the placed recording whose script range ends nearest before it, starting at the predecessor's file end (butt-join) or, with tightening, a set pause after the predecessor's speech end.

**Break**: Master-script words that no recording covers, skipped where a join follows its predecessor. A break is reported (and optionally marked on the timeline) but adds no time to the timeline.

**Speech guard**: The rule that the spoken words of two unrelated recordings (sharing no matched word) never overlap on the timeline: a recording that would overlap is moved later, with a warning. Silent edges may overlap.

**Unknown recording**: A recording the chain timeline cannot place by script position (no clear region, a tie, no usable anchor, nothing to follow, or a zero-length file). It is listed in the report with its reason and placed after all placed recordings on the Unused track, never guessed (a zero-length file is listed but not exported).

**Unused track**: The last timeline track, named `Unused`, holding the unknown recordings back to back after the end of the placed recordings.

**Decisions file**: A JSON file of a person's placement choices, keyed by bare file name: `"unknown"` or `{"first_word": N, "last_word": M}`. It is applied on the next run and beats every automatic rule.
