Measured at Python, Mac 2b44a3b, C, Mac 2b44a3b, C, ESP32 2b44a3b.

| Measure | Python, Mac | C, Mac | C, ESP32 |
|---|---|---|---|
| Clips | 30 | 30 | 12 |
| Audio (s) | 54.3 | 54.3 | 21.7 |
| Too long for the workspace | 0 | 2 | 1 |
| Transcript same as Python | — | 28/28 | 11/11 |
| Action same as Python | — | 28/28 | 11/11 |
| Front end, one pass (ms per clip) | 0.5 | 0.4 | 124.2 |
| Speech model and search (ms per clip) | 27.9 | 7.1 | 3742.3 |
| Text routing (ms per clip) | 3.2 | 1.4 | 934.8 |
| End to end (ms per clip) | 31.6 | 9.4 | 4925.4 |
| Real-time factor (time / audio) | 0.02 | 0.01 | 2.99 |
| Typed sample (ms) | 6.0 | 2.1 | 1236.8 |
| Text model tokens/s | — | 7633.3 | 13.6 |
| Word error rate | 0.5357 | 0.5714 | 0.2 |
| Action same as typed words | 14/30 | 13/30 | 10/12 |
| Right action, not [] | 12 | 11 | 9 |
| No action where one was wanted | 12 | 13 | 2 |
| Wrong action, not [] | 4 | 4 | 0 |
| Of those, no action was wanted | 1 | 1 | 0 |
| Flash used (bytes) | — | — | 1992017 |
| Flash for the app (bytes) | — | — | 3145728 |
| Static RAM (bytes) | — | — | 120064 |
| Static RAM limit reported (bytes) | — | — | 327680 |
| Shared workspace (bytes) | — | 92000 | 92000 |
| Text model needs (bytes) | — | 72348 | 72348 |
| Whole speech model needs (bytes) | — | 133360 | 133360 |
| Speech steps in the workspace | — | 96 | 96 |
| Speech steps of the whole model | — | 144 | 144 |
| Longest clip it hears (s) | — | 3.54 | 3.54 |
| Longest clip, whole workspace (s) | — | 5.46 | 5.46 |
| Search and front end, heap (bytes) | — | 46288 | 46144 |
| Heap free before (bytes) | — | — | 114508 |
| Heap free after (bytes) | — | — | 114516 |
| Lowest heap free (bytes) | — | — | 85728 |
| Largest free block after (bytes) | — | — | 65524 |
