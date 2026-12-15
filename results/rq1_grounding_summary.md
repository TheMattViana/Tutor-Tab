# Extraction + grounding summary

Verified = the pitch check found the stated note/chord being played near the utterance.

| system | videos | hours | events | events/h | positions | chords | verified | by category |
|---|---|---|---|---|---|---|---|---|
| fewshot | 224 | 56.4 | 21959 | 389 | 10229 | 5083 | 13255/14897 (89%) | open_chord 7429/8571 (87%); riff_solo 5826/6326 (92%) |
| fewshot_ctx | 224 | 56.4 | 21347 | 378 | 10107 | 5061 | 13094/14736 (89%) | open_chord 7387/8527 (87%); riff_solo 5707/6209 (92%) |
| rules | 224 | 56.4 | 10534 | 187 | 6769 | 896 | 6904/7665 (90%) | open_chord 3843/4375 (88%); riff_solo 3061/3290 (93%) |
| zeroshot | 224 | 56.4 | 21216 | 376 | 10202 | 4779 | 12983/14501 (90%) | open_chord 7316/8386 (87%); riff_solo 5667/6115 (93%) |
