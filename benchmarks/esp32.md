# C, ESP32

Commit 2b44a3b with changes, 2026-12-13, project tv-remote-actions run 4.

| Measure | Value |
|---|---|
| Clips | 12 |
| Audio (s) | 21.7 |
| Too long for the workspace | 1 |
| Transcript same as Python | 11/11 |
| Action same as Python | 11/11 |
| Front end, one pass (ms per clip) | 124.2 |
| Speech model and search (ms per clip) | 3742.3 |
| Text routing (ms per clip) | 934.8 |
| End to end (ms per clip) | 4925.4 |
| Real-time factor (time / audio) | 2.99 |
| Typed sample (ms) | 1236.8 |
| Text model tokens/s | 13.6 |
| Word error rate | 0.2 |
| Action same as typed words | 10/12 |
| Right action, not [] | 9 |
| No action where one was wanted | 2 |
| Wrong action, not [] | 0 |
| Of those, no action was wanted | 0 |
| Flash used (bytes) | 1992017 |
| Flash for the app (bytes) | 3145728 |
| Static RAM (bytes) | 120064 |
| Static RAM limit reported (bytes) | 327680 |
| Shared workspace (bytes) | 92000 |
| Text model needs (bytes) | 72348 |
| Whole speech model needs (bytes) | 133360 |
| Speech steps in the workspace | 96 |
| Speech steps of the whole model | 144 |
| Longest clip it hears (s) | 3.54 |
| Longest clip, whole workspace (s) | 5.46 |
| Search and front end, heap (bytes) | 46144 |
| Heap free before (bytes) | 114508 |
| Heap free after (bytes) | 114516 |
| Lowest heap free (bytes) | 85728 |
| Largest free block after (bytes) | 65524 |

Times in ms.

| Clip | s | Heard | Python heard | Action | Typed action | Front | Speech+search | Text | End to end | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| channel one hundred and five | 1.269 | channel 105 | channel 105 | [] | [] | 95.48 | 3004.77 | 418.35 | 3614.07 | 0 |
| mute the tv | 0.834 | mute the tv | mute the tv | [{"action":"mute"}] | [{"action":"mute"}] | 61.87 | 2074.07 | 1219.14 | 3416.96 | 0 |
| skip forward | 0.772 | skip forward | skip forward | [{"action":"skip_forward","count":3}] | [{"action":"skip_forward","count":3}] | 57.33 | 1953.64 | 1855.95 | 3924.25 | 0 |
| switch to hdmi three | 1.567 | switch to hdmi 3 | switch to hdmi 3 | [{"action":"switch_input","input":"hdmi3"}] | [{"action":"switch_input","input":"hdmi3"}] | 118.35 | 3569.89 | 0.07 | 3806.65 | 0 |
| volume fifty six | 1.162 | volume 56 | volume 56 | [{"action":"volume_set","level":56}] | [{"action":"volume_set","level":56}] | 87.07 | 2767.64 | 0.1 | 2941.88 | 0 |
| open netflix | 0.848 |  |  | [] | [{"action":"open_app","app":"netflix"}] | 63.4 | 2121.63 | 0.06 | 2248.5 | 0 |
| recorded: Amazon | 1.5 | amazon | amazon | [{"action":"open_app","app":"prime_video"}] | [{"action":"open_app","app":"prime_video"}] | 113.0 | 3341.94 | 2153.89 | 5721.82 | 0 |
| recorded: Put Netflix on. | 1.62 | put netflix | put netflix | [{"action":"open_app","app":"netflix"}] | [{"action":"open_app","app":"netflix"}] | 122.17 | 3614.61 | 2026.89 | 5885.85 | 0 |
| recorded: Subtitles on please. | 1.92 | subtitles on please | subtitles on please | [{"action":"captions_on"}] | [{"action":"captions_on"}] | 145.09 | 4291.92 | 1388.73 | 5970.83 | 0 |
| recorded: Yo, it's too loud. | 3.06 | yo is too loud | yo is too loud | [{"action":"volume_down","count":1}] | [{"action":"volume_down","count":1}] | 232.12 | 6689.29 | 0.18 | 7153.7 | 0 |
| mute the tv, padded to the limit | 3.555 | mute the tv | mute the tv | [{"action":"mute"}] | [{"action":"mute"}] | 270.19 | 7735.73 | 1219.12 | 9495.24 | 0 |
| mute the tv, padded to a frame over | 3.565 |  | mute the tv |  | [{"action":"mute"}] | 270.98 | 0.0 | 0.0 | 0.01 | -1 |
| volume fifty six | 0.0 | volume fifty six | volume fifty six | [{"action":"volume_set","level":56}] | [{"action":"volume_set","level":56}] | 0.0 | 0.0 | 0.15 | 0.15 | 0 |
| switch to hdmi two | 0.0 | switch to hdmi two | switch to hdmi two | [{"action":"switch_input","input":"hdmi2"}] | [{"action":"switch_input","input":"hdmi2"}] | 0.0 | 0.0 | 0.06 | 0.06 | 0 |
| open netflix | 0.0 | open netflix | open netflix | [{"action":"open_app","app":"netflix"}] | [{"action":"open_app","app":"netflix"}] | 0.0 | 0.0 | 2026.85 | 2026.85 | 0 |
| mute it and turn off the tv | 0.0 | mute it and turn off the tv | mute it and turn off the tv | [{"action":"mute"},{"action":"power_off"}] | [{"action":"mute"},{"action":"power_off"}] | 0.0 | 0.0 | 2422.28 | 2422.28 | 0 |
| go back to the home screen | 0.0 | go back to the home screen | go back to the home screen | [{"action":"home"}] | [{"action":"home"}] | 0.0 | 0.0 | 1349.77 | 1349.77 | 0 |
| turn on the captions please | 0.0 | turn on the captions please | turn on the captions please | [{"action":"captions_on"}] | [{"action":"captions_on"}] | 0.0 | 0.0 | 1476.17 | 1476.17 | 0 |
| put on channel seven | 0.0 | put on channel seven | put on channel seven | [{"action":"channel_set","channel":"7"}] | [{"action":"channel_set","channel":"7"}] | 0.0 | 0.0 | 2115.89 | 2115.89 | 0 |
| what time is it | 0.0 | what time is it | what time is it | [] | [] | 0.0 | 0.0 | 503.31 | 503.31 | 0 |
