"""Replay the six saved Hugging Face token-ID fixtures against sdzig-validate."""
import argparse
from pathlib import Path
import subprocess


PROMPTS = (
    "a photo of an astronaut riding a horse on mars",
    "I'm 42 years old and don't like 3.14% of things",
    "the 1st, 2nd, 3rd and 4th of July 2024",
    "café naïve résumé — unicode test",
    "a 5-component system (v2.0)",
    "don't stop believin' hold on to 1999",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validator", type=Path)
    parser.add_argument("vocabulary", type=Path, help="sdzig combined text vocabulary")
    args = parser.parse_args()
    fixtures = Path(__file__).parent / "tok_sweep"
    for index, prompt in enumerate(PROMPTS):
        result = subprocess.run(
            [args.validator.resolve(), "tok", args.vocabulary, fixtures / f"ids_{index}.bin", prompt],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if "mismatches: 0/77" not in result.stdout.splitlines():
            raise SystemExit(result.stdout)
        print(f"PASS {prompt}")


if __name__ == "__main__":
    main()
