#!/bin/sh
# Run from the checkout root after zig build.
set -eu
vocab=${1:?supply the combined CLIP text vocabulary}
index=0
while IFS= read -r prompt; do
    ./zig-out/bin/sdzig-validate tok "$vocab" ".ref/tok_sweep/ids_$index.bin" "$prompt"
    index=$((index + 1))
done <<'PROMPTS'
a photo of an astronaut riding a horse on mars
I'm 42 years old and don't like 3.14% of things
the 1st, 2nd, 3rd and 4th of July 2024
café naïve résumé — unicode test
a 5-component system (v2.0)
don't stop believin' hold on to 1999
PROMPTS
