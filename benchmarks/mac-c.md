# C, Mac

Commit 2b44a3b with changes, 2026-12-13, project tv-remote-actions run 4.

| Measure | Value |
|---|---|
| Clips | 30 |
| Audio (s) | 54.3 |
| Too long for the workspace | 2 |
| Transcript same as Python | 28/28 |
| Action same as Python | 28/28 |
| Front end, one pass (ms per clip) | 0.4 |
| Speech model and search (ms per clip) | 7.1 |
| Text routing (ms per clip) | 1.4 |
| End to end (ms per clip) | 9.4 |
| Real-time factor (time / audio) | 0.01 |
| Typed sample (ms) | 2.1 |
| Text model tokens/s | 7633.3 |
| Word error rate | 0.5714 |
| Action same as typed words | 13/30 |
| Right action, not [] | 11 |
| No action where one was wanted | 13 |
| Wrong action | 4 |
| Action where none was wanted | 1 |
| Shared workspace (bytes) | 92000 |
| Text model needs (bytes) | 72348 |
| Whole speech model needs (bytes) | 133360 |
| Speech steps in the workspace | 96 |
| Speech steps of the whole model | 144 |
| Longest clip it hears (s) | 3.54 |
| Longest clip, whole workspace (s) | 5.46 |
| Search and front end, heap (bytes) | 46288 |

Times in ms.

| Clip | s | Heard | Python heard | Action | Typed action | Front | Speech+search | Text | End to end | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| channel one hundred and five | 1.27 | channel 105 | channel 105 | [] | [] | 0.33 | 6.5 | 1.47 | 8.62 | 0 |
| mute the tv | 0.83 | mute the tv | mute the tv | [{"action":"mute"}] | [{"action":"mute"}] | 0.19 | 4.0 | 2.09 | 6.47 | 0 |
| skip forward | 0.77 | skip forward | skip forward | [{"action":"skip_forward","count":3}] | [{"action":"skip_forward","count":3}] | 0.18 | 3.54 | 3.18 | 7.07 | 0 |
| switch to hdmi three | 1.57 | switch to hdmi 3 | switch to hdmi 3 | [{"action":"switch_input","input":"hdmi3"}] | [{"action":"switch_input","input":"hdmi3"}] | 0.37 | 6.54 | 0.0 | 7.28 | 0 |
| volume fifty six | 1.16 | volume 56 | volume 56 | [{"action":"volume_set","level":56}] | [{"action":"volume_set","level":56}] | 0.3 | 5.04 | 0.0 | 5.65 | 0 |
| open netflix | 0.85 |  |  | [] | [{"action":"open_app","app":"netflix"}] | 0.2 | 3.75 | 0.0 | 4.15 | 0 |
| turn off the tv | 0.92 | toggle the tv | toggle the tv | [{"action":"power_toggle"}] | [{"action":"power_off"}] | 0.23 | 4.56 | 2.39 | 7.41 | 0 |
| search bravo alpha tango | 1.52 | search bravo off the time go | search bravo off the time go | [{"action":"search","query":"ben"}] | [] | 0.36 | 7.33 | 4.72 | 12.78 | 0 |
| go to settings | 0.85 | go to sense | go to sense | [{"action":"switch_input","input":"next"}] | [{"action":"settings"}] | 0.23 | 4.09 | 3.7 | 8.25 | 0 |
| pause | 0.47 |  |  | [] | [{"action":"pause"}] | 0.11 | 2.81 | 0.0 | 3.03 | 0 |
| volume twenty | 0.76 | volume 20 | volume 20 | [{"action":"volume_set","level":20}] | [{"action":"volume_set","level":20}] | 0.18 | 3.48 | 0.0 | 3.84 | 0 |
| recorded: Amazon | 1.32 | happens | happens | [] | [{"action":"open_app","app":"prime_video"}] | 0.35 | 5.43 | 0.0 | 6.13 | 0 |
| recorded: L-Loud? | 1.8 |  |  | [] | [{"action":"volume_down","count":1}] | 0.43 | 7.38 | 0.0 | 8.25 | 0 |
| recorded: Netflix. | 1.8 | nex | nex | [] | [{"action":"open_app","app":"netflix"}] | 0.49 | 7.11 | 0.0 | 8.09 | 0 |
| recorded: It's too loud. | 2.52 |  |  | [] | [{"action":"volume_down","count":1}] | 0.63 | 10.71 | 0.0 | 11.98 | 0 |
| recorded: subtitles | 1.68 | sort | sort | [] | [{"action":"captions_off"}] | 0.43 | 6.58 | 0.0 | 7.44 | 0 |
| recorded: Can we put Netflix on, please? | 2.58 | component | component | [{"action":"switch_input","input":"component"}] | [{"action":"open_app","app":"netflix"}] | 0.66 | 10.4 | 3.63 | 15.35 | 0 |
| recorded: Netflix on. | 1.92 | nex | nex | [] | [{"action":"open_app","app":"netflix"}] | 0.46 | 7.98 | 0.0 | 8.9 | 0 |
| recorded: It is way too loud. | 2.16 |  |  | [] | [{"action":"volume_down","count":1}] | 0.54 | 9.32 | 0.0 | 10.4 | 0 |
| recorded: Subtitles on please. | 1.92 | subtitles on please | subtitles on please | [{"action":"captions_on"}] | [{"action":"captions_on"}] | 0.48 | 8.07 | 2.38 | 11.41 | 0 |
| recorded: Amazon | 1.5 | amazon | amazon | [{"action":"open_app","app":"prime_video"}] | [{"action":"open_app","app":"prime_video"}] | 0.38 | 5.91 | 3.71 | 10.37 | 0 |
| recorded: Amazon | 2.04 | amazon | amazon | [{"action":"open_app","app":"prime_video"}] | [{"action":"open_app","app":"prime_video"}] | 0.5 | 7.84 | 3.76 | 12.59 | 0 |
| recorded: Thank you. | 3.66 |  |  |  | [] | 0.92 | 0.0 | 0.0 | 0.0 | -1 |
| recorded: It's way too loud. | 1.44 |  |  | [] | [{"action":"volume_down","count":1}] | 0.34 | 6.39 | 0.0 | 7.08 | 0 |
| recorded: Put Netflix on. | 1.62 | put netflix | put netflix | [{"action":"open_app","app":"netflix"}] | [{"action":"open_app","app":"netflix"}] | 0.38 | 6.61 | 3.72 | 11.09 | 0 |
| recorded: Subtitles on please. | 3.06 | is please | is please | [] | [{"action":"captions_on"}] | 0.89 | 12.59 | 0.0 | 14.37 | 0 |
| recorded: Switch to HDMI 2. | 2.1 | switch to h m i say | switch to h m i say | [] | [{"action":"switch_input","input":"hdmi2"}] | 0.53 | 8.86 | 1.01 | 10.93 | 0 |
| recorded: Yo, it's too loud. | 3.06 | yo is too loud | yo is too loud | [{"action":"volume_down","count":1}] | [{"action":"volume_down","count":1}] | 0.78 | 13.08 | 0.0 | 14.63 | 0 |
| mute the tv, padded to the limit | 3.56 | mute the tv | mute the tv | [{"action":"mute"}] | [{"action":"mute"}] | 0.94 | 14.29 | 2.14 | 18.31 | 0 |
| mute the tv, padded to a frame over | 3.56 |  | mute the tv |  | [{"action":"mute"}] | 0.91 | 0.0 | 0.0 | 0.0 | -1 |
| volume fifty six | 0.0 | volume fifty six | volume fifty six | [{"action":"volume_set","level":56}] | [{"action":"volume_set","level":56}] | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| switch to hdmi two | 0.0 | switch to hdmi two | switch to hdmi two | [{"action":"switch_input","input":"hdmi2"}] | [{"action":"switch_input","input":"hdmi2"}] | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| open netflix | 0.0 | open netflix | open netflix | [{"action":"open_app","app":"netflix"}] | [{"action":"open_app","app":"netflix"}] | 0.0 | 0.0 | 3.5 | 3.5 | 0 |
| mute it and turn off the tv | 0.0 | mute it and turn off the tv | mute it and turn off the tv | [{"action":"mute"},{"action":"power_off"}] | [{"action":"mute"},{"action":"power_off"}] | 0.0 | 0.0 | 4.11 | 4.11 | 0 |
| go back to the home screen | 0.0 | go back to the home screen | go back to the home screen | [{"action":"home"}] | [{"action":"home"}] | 0.0 | 0.0 | 2.3 | 2.3 | 0 |
| turn on the captions please | 0.0 | turn on the captions please | turn on the captions please | [{"action":"captions_on"}] | [{"action":"captions_on"}] | 0.0 | 0.0 | 2.52 | 2.52 | 0 |
| put on channel seven | 0.0 | put on channel seven | put on channel seven | [{"action":"channel_set","channel":"7"}] | [{"action":"channel_set","channel":"7"}] | 0.0 | 0.0 | 3.61 | 3.61 | 0 |
| what time is it | 0.0 | what time is it | what time is it | [] | [] | 0.0 | 0.0 | 0.82 | 0.82 | 0 |
