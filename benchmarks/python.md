# Python, Mac

Commit 2b44a3b with changes, 2026-12-13, project tv-remote-actions run 4.

| Measure | Value |
|---|---|
| Clips | 30 |
| Audio (s) | 54.3 |
| Too long for the workspace | 0 |
| Transcript same as Python | — |
| Action same as Python | — |
| Front end, one pass (ms per clip) | 0.5 |
| Speech model and search (ms per clip) | 27.9 |
| Text routing (ms per clip) | 3.2 |
| End to end (ms per clip) | 31.6 |
| Real-time factor (time / audio) | 0.02 |
| Typed sample (ms) | 6.0 |
| Text model tokens/s | — |
| Word error rate | 0.5357 |
| Action same as typed words | 14/30 |
| Right action, not [] | 12 |
| No action where one was wanted | 12 |
| Wrong action | 4 |
| Action where none was wanted | 1 |

Times in ms.

| Clip | s | Heard | Python heard | Action | Typed action | Front | Speech+search | Text | End to end | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| channel one hundred and five | 1.27 | channel 105 | channel 105 | [] | [] | 1.19 | 27.24 | 3.04 | 31.47 | 0 |
| mute the tv | 0.83 | mute the tv | mute the tv | [{"action":"mute"}] | [{"action":"mute"}] | 0.25 | 14.96 | 5.06 | 20.27 | 0 |
| skip forward | 0.77 | skip forward | skip forward | [{"action":"skip_forward","count":3}] | [{"action":"skip_forward","count":3}] | 0.23 | 13.22 | 7.06 | 20.51 | 0 |
| switch to hdmi three | 1.57 | switch to hdmi 3 | switch to hdmi 3 | [{"action":"switch_input","input":"hdmi3"}] | [{"action":"switch_input","input":"hdmi3"}] | 2.26 | 31.87 | 0.05 | 34.19 | 0 |
| volume fifty six | 1.16 | volume 56 | volume 56 | [{"action":"volume_set","level":56}] | [{"action":"volume_set","level":56}] | 0.33 | 19.69 | 0.06 | 20.08 | 0 |
| open netflix | 0.85 |  |  | [] | [{"action":"open_app","app":"netflix"}] | 0.25 | 12.34 | 0.01 | 12.6 | 0 |
| turn off the tv | 0.92 | toggle the tv | toggle the tv | [{"action":"power_toggle"}] | [{"action":"power_off"}] | 0.24 | 16.63 | 5.7 | 22.58 | 0 |
| search bravo alpha tango | 1.52 | search bravo off the time go | search bravo off the time go | [{"action":"search","query":"ben"}] | [] | 0.36 | 25.25 | 10.32 | 35.93 | 0 |
| go to settings | 0.85 | go to sense | go to sense | [{"action":"switch_input","input":"next"}] | [{"action":"settings"}] | 0.23 | 14.82 | 7.98 | 23.03 | 0 |
| pause | 0.47 |  |  | [] | [{"action":"pause"}] | 0.18 | 11.09 | 0.01 | 11.28 | 0 |
| volume twenty | 0.76 | volume 20 | volume 20 | [{"action":"volume_set","level":20}] | [{"action":"volume_set","level":20}] | 0.21 | 13.61 | 0.01 | 13.83 | 0 |
| recorded: Amazon | 1.32 | happens | happens | [] | [{"action":"open_app","app":"prime_video"}] | 0.3 | 21.02 | 0.06 | 21.37 | 0 |
| recorded: L-Loud? | 1.8 |  |  | [] | [{"action":"volume_down","count":1}] | 0.41 | 22.94 | 0.01 | 23.36 | 0 |
| recorded: Netflix. | 1.8 | nex | nex | [] | [{"action":"open_app","app":"netflix"}] | 0.39 | 26.78 | 0.01 | 27.18 | 0 |
| recorded: It's too loud. | 2.52 |  |  | [] | [{"action":"volume_down","count":1}] | 0.57 | 37.64 | 0.02 | 38.22 | 0 |
| recorded: subtitles | 1.68 | sort | sort | [] | [{"action":"captions_off"}] | 0.41 | 24.74 | 0.01 | 25.16 | 0 |
| recorded: Can we put Netflix on, please? | 2.58 | component | component | [{"action":"switch_input","input":"component"}] | [{"action":"open_app","app":"netflix"}] | 0.54 | 37.72 | 7.38 | 45.65 | 0 |
| recorded: Netflix on. | 1.92 | nex | nex | [] | [{"action":"open_app","app":"netflix"}] | 0.42 | 29.26 | 0.02 | 29.7 | 0 |
| recorded: It is way too loud. | 2.16 |  |  | [] | [{"action":"volume_down","count":1}] | 0.5 | 26.78 | 0.01 | 27.29 | 0 |
| recorded: Subtitles on please. | 1.92 | subtitles on please | subtitles on please | [{"action":"captions_on"}] | [{"action":"captions_on"}] | 0.43 | 29.26 | 5.65 | 35.33 | 0 |
| recorded: Amazon | 1.5 | amazon | amazon | [{"action":"open_app","app":"prime_video"}] | [{"action":"open_app","app":"prime_video"}] | 0.34 | 22.26 | 8.22 | 30.82 | 0 |
| recorded: Amazon | 2.04 | amazon | amazon | [{"action":"open_app","app":"prime_video"}] | [{"action":"open_app","app":"prime_video"}] | 0.48 | 28.67 | 8.03 | 37.18 | 0 |
| recorded: Thank you. | 3.66 |  |  | [] | [] | 0.74 | 44.38 | 0.02 | 45.14 | 0 |
| recorded: It's way too loud. | 1.44 |  |  | [] | [{"action":"volume_down","count":1}] | 0.35 | 18.78 | 0.01 | 19.13 | 0 |
| recorded: Put Netflix on. | 1.62 | put netflix | put netflix | [{"action":"open_app","app":"netflix"}] | [{"action":"open_app","app":"netflix"}] | 0.35 | 41.19 | 7.84 | 49.38 | 0 |
| recorded: Subtitles on please. | 3.06 | is please | is please | [] | [{"action":"captions_on"}] | 0.8 | 49.08 | 0.02 | 49.9 | 0 |
| recorded: Switch to HDMI 2. | 2.1 | switch to h m i say | switch to h m i say | [] | [{"action":"switch_input","input":"hdmi2"}] | 0.49 | 32.93 | 3.42 | 36.84 | 0 |
| recorded: Yo, it's too loud. | 3.06 | yo is too loud | yo is too loud | [{"action":"volume_down","count":1}] | [{"action":"volume_down","count":1}] | 0.62 | 45.38 | 0.03 | 46.03 | 0 |
| mute the tv, padded to the limit | 3.56 | mute the tv | mute the tv | [{"action":"mute"}] | [{"action":"mute"}] | 0.76 | 49.51 | 5.25 | 55.52 | 0 |
| mute the tv, padded to a frame over | 3.56 | mute the tv | mute the tv | [{"action":"mute"}] | [{"action":"mute"}] | 0.71 | 48.74 | 10.08 | 59.52 | 0 |
| volume fifty six | 0.0 | volume fifty six | volume fifty six | [{"action":"volume_set","level":56}] | [{"action":"volume_set","level":56}] | 0.0 | 0.0 | 0.03 | 0.03 | 0 |
| switch to hdmi two | 0.0 | switch to hdmi two | switch to hdmi two | [{"action":"switch_input","input":"hdmi2"}] | [{"action":"switch_input","input":"hdmi2"}] | 0.0 | 0.0 | 0.01 | 0.01 | 0 |
| open netflix | 0.0 | open netflix | open netflix | [{"action":"open_app","app":"netflix"}] | [{"action":"open_app","app":"netflix"}] | 0.0 | 0.0 | 14.1 | 14.1 | 0 |
| mute it and turn off the tv | 0.0 | mute it and turn off the tv | mute it and turn off the tv | [{"action":"mute"},{"action":"power_off"}] | [{"action":"mute"},{"action":"power_off"}] | 0.0 | 0.0 | 10.91 | 10.91 | 0 |
| go back to the home screen | 0.0 | go back to the home screen | go back to the home screen | [{"action":"home"}] | [{"action":"home"}] | 0.0 | 0.0 | 5.88 | 5.88 | 0 |
| turn on the captions please | 0.0 | turn on the captions please | turn on the captions please | [{"action":"captions_on"}] | [{"action":"captions_on"}] | 0.0 | 0.0 | 6.21 | 6.21 | 0 |
| put on channel seven | 0.0 | put on channel seven | put on channel seven | [{"action":"channel_set","channel":"7"}] | [{"action":"channel_set","channel":"7"}] | 0.0 | 0.0 | 8.48 | 8.48 | 0 |
| what time is it | 0.0 | what time is it | what time is it | [] | [] | 0.0 | 0.0 | 2.63 | 2.63 | 0 |
