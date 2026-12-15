"""Draw matched word sequences independently of the physics and policy."""
import argparse
import csv
from pathlib import Path
from random import Random

from track1.spell.paint import BACK

BANDS = {"5-6":(5,6),"7-9":(7,8,9),"10-12":(10,11,12)}
WORDS = Path(__file__).with_name("digit_words.txt")


def eligible(word):
    return (len(word)==4 and all(BACK.get(k,"").isdigit() for k in word)
            and BACK[word[0]]!="0")


def draw(first=2000,groups=40,seed=20261215):
    pool = WORDS.read_text(encoding="utf-8").split()
    if len(set(pool))!=len(pool) or not all(map(eligible,pool)):
        raise ValueError("Word list contains duplicate or invalid prompts")
    rng = Random(seed)
    # All three overlap bands see the same distribution of first words.
    # Separate scene seeds ensure that the 120 trials use 120 physical drops.
    starters = rng.sample([w for w in pool if len(set(w))>=3],groups)
    for group,starter in enumerate(starters):
        choices = [w for w in pool if w!=starter]
        for offset,(band,sizes) in enumerate(BANDS.items()):
            for _ in range(50000):
                second,third = rng.sample(choices,2)
                count = len(set(starter+second+third))
                if count in sizes:
                    yield dict(seed=first+3*group+offset,band=band,distinct=count,
                               word1=starter,word2=second,word3=third)
                    break
            else:
                raise ValueError(f"No eligible triple found for {starter} in {band}")


def load(path):
    with path.open(encoding="utf-8",newline="") as stream:
        trials = {}
        for row in csv.DictReader(stream):
            words = [row[f"word{n}"] for n in range(1,4)]
            size = len(set("".join(words)))
            seed = int(row["seed"])
            if (len(set(words))!=3 or not all(map(eligible,words))
                    or size not in BANDS[row["band"]] or size!=int(row["distinct"])
                    or seed in trials):
                raise ValueError(f"Invalid schedule entry for seed {seed}")
            trials[seed] = words
    if not trials:
        raise ValueError("Empty schedule")
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--first",type=int,default=2000)
    parser.add_argument("--groups",type=int,default=40)
    parser.add_argument("--seed",type=int,default=20261215)
    args = parser.parse_args()
    if args.first<0 or args.groups<1:
        parser.error("Use a nonnegative first seed and positive group count")
    rows = list(draw(args.first,args.groups,args.seed))
    with args.output.open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(load(args.output)),"valid word sequences")


if __name__=="__main__":
    main()
