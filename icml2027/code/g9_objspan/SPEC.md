# G9 spec: object-name heads vs question heads (user request 2026-12-09)
Question: do the question-word heads read the image because of the object NAME (direct object matching) or because of the QUESTION
(translating the question into a place)? New reading places on the same 600 strips per corpus (code: objspan.py docstring):
name_span (name only, at the name = "obj-span"), name_last, refq_full (re-finds published referring-qspan), refq_name, refq_frame.
Analysis: (1) overlap of top-100 groups: name_span vs refq_full / refq_name / refq_frame / published 12 settings (esp. ordinal-qspan,
which names no object); (2) knockout + steering of name_span (R=20), name_last, refq_name, refq_frame (R=10) top-100 groups on the
199 grids, as in the main table. Prediction if referring question-word heads are object heads: name_span ~ refq_name ~ refq_full,
far from ordinal-qspan, and name_span groups block/steer like the referring question-word groups.
Test run: 3 strips per corpus; checks: spans decode to the name / "Find the ." / last token; finite scores; refq_full top heads
resemble the published referring-qspan top heads. Then disc (2 jobs), mean, eval (2 jobs).
Strips: $W/e24/disc4b/strips (the 8B 600-strip copies were not kept; same seed -> same images and target panels; COCO names identical,
comic names written by the 4B model). refq_full checks the re-found referring groups against the published ones.
