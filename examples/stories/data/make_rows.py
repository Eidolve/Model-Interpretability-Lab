"""Rows for the studies on the trained story model. Run once; the row files beside this script are its output.

    python make_rows.py

Every name, place and thing is one token for the model, so the prompts of one variant have one token shape
and a position column means the same thing in every example.
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
NAMES = ["Tom", "Sam", "Ben", "Max", "Anna", "Tim", "Jack", "Lucy", "Jane", "Bob", "Sue", "Amy", "Joe", "Mark", "John", "Mary",
         "Emma", "Billy", "Leo", "Kim"]
PLACES = ["park", "store", "beach", "zoo", "farm", "lake", "shop", "school", "garden", "house", "kitchen", "yard"]
THINGS = ["ball", "book", "doll", "car", "hat", "cookie", "apple", "flower", "box", "cup", "bear"]
VERBS = ["gave", "threw", "showed", "handed", "passed"]
PLAIN = ["The sun was bright.", "It was a nice day.", "The sky was blue.", "The birds sang a song.", "There were many trees.",
         "The grass was green.", "A little dog ran by.", "The wind was soft.", "It was very quiet.", "The flowers smelled good.",
         "A big cloud went by.", "The day was warm."]


def write(name, rows):
    (HERE / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(name, len(rows))


def indirect_object(count=120, seed=0):
    """`A and B went to the PLACE. S VERB the THING to` -> the name that is not S. The counterfactual names the other giver."""
    rng = random.Random(seed)
    rows = []
    for item in range(count):
        a, b = rng.sample(NAMES, 2)
        place, thing, verb = rng.choice(PLACES), rng.choice(THINGS), rng.choice(VERBS)
        giver, other = (b, a) if item % 2 == 0 else (a, b)
        text = "{a} and {b} went to the {place}. {s} {verb} the {thing} to"
        rows.append({"prompt": text.format(a=a, b=b, place=place, s=giver, verb=verb, thing=thing),
                     "counterfactual": text.format(a=a, b=b, place=place, s=other, verb=verb, thing=thing),
                     "answer": " " + other, "wrong": " " + giver, "giver": "second" if item % 2 == 0 else "first",
                     "verb": verb, "item": item})
    return rows


def giver(count=200, seed=2):
    """The same sentences scored as first-mentioned name against second-mentioned name, with who gave as a label."""
    rng = random.Random(seed)
    rows = []
    for item in range(count):
        a, b = rng.sample(NAMES, 2)
        place, thing, verb = rng.choice(PLACES), rng.choice(THINGS), rng.choice(VERBS)
        second = item % 2
        text = "{a} and {b} went to the {place}. {s} {verb} the {thing} to"
        rows.append({"prompt": text.format(a=a, b=b, place=place, s=b if second else a, verb=verb, thing=thing),
                     "counterfactual": text.format(a=a, b=b, place=place, s=a if second else b, verb=verb, thing=thing),
                     "answer": " " + a, "wrong": " " + b, "giver_second": second, "item": item})
    return rows


def context(count=80, seed=1):
    """One story under changes of wording that keep the facts, changes of the facts, and a sentence about a third person."""
    rng = random.Random(seed)
    rows = []
    for item in range(count):
        a, b, c = rng.sample(NAMES, 3)
        place, thing = rng.choice(PLACES), rng.choice(THINGS)
        giver, other = (b, a) if item % 2 == 0 else (a, b)
        plain = rng.sample(PLAIN, 8)
        end = f" {giver} gave the {thing} to"

        def row(variant, kind, text, answer, wrong):
            rows.append({"prompt": text, "answer": " " + answer, "wrong": " " + wrong, "variant": variant, "class": kind,
                         "giver": "second" if item % 2 == 0 else "first", "item": item})

        start = f"{a} and {b} went to the {place}."
        row("base", "base", start + end, other, giver)
        row("names swapped", "same facts", f"{b} and {a} went to the {place}." + end, other, giver)
        row("with", "same facts", f"{a} went to the {place} with {b}." + end, other, giver)
        row("one day", "same facts", "One day, " + start + end, other, giver)
        row("2 sentences between", "same facts", start + " " + " ".join(plain[:2]) + end, other, giver)
        row("8 sentences between", "same facts", start + " " + " ".join(plain) + end, other, giver)
        row("third person between", "third person", start + f" {c} was at home." + end, other, c)
        row("third person first", "third person", f"{c} was at home. " + start + end, other, c)
        row("other giver", "other facts", start + f" {other} gave the {thing} to", giver, other)
        row("partner replaced", "other facts", (f"{c} and {b}" if other == a else f"{a} and {c}") + f" went to the {place}." + end, c, other)
    return rows


WOMEN = ["Anna", "Lucy", "Jane", "Sue", "Amy", "Mary", "Emma", "Kim"]
MEN = ["Tom", "Sam", "Ben", "Max", "Tim", "Jack", "Bob", "Joe", "Mark", "John"]
COLOURS = ["red", "blue", "green", "yellow", "black", "white", "brown"]
OWNED = ["ball", "hat", "car", "box", "cup", "book"]
ANIMALS = [("dog", "dogs"), ("bird", "birds"), ("boy", "boys"), ("girl", "girls")]
NEAR = [("tree", "trees"), ("house", "houses"), ("car", "cars"), ("box", "boxes")]


def abilities(count=40, seed=3):
    """Four abilities, each under three conditions, alone and with the deciding fact stated again before the question.

    plain: the shortest text. long: four plain sentences, or a longer subject, in between. competing: a rival for
    the answer is added (a third person, a third owner, a noun of the other number, a person of the other gender).
    """
    rng = random.Random(seed)
    rows = []

    def row(ability, condition, support, item, text, answer, wrong, **more):
        rows.append({"prompt": text, "answer": " " + answer, "wrong": " " + wrong, "ability": ability, "condition": condition,
                     "support": support, "item": item, **more})

    for item in range(count):
        between = " " + " ".join(rng.sample(PLAIN, 4))
        # who gets the thing: the other person, not the giver
        a, b, c = rng.sample(NAMES, 3)
        place, thing = rng.choice(PLACES), rng.choice(THINGS)
        giver, other = (b, a) if item % 2 == 0 else (a, b)
        start, end, again = f"{a} and {b} went to the {place}.", f" {giver} gave the {thing} to", f" {a} and {b} were at the {place}."
        for support, extra in (("alone", ""), ("restated", again)):
            row("who gets it", "plain", support, item, start + extra + end, other, giver)
            row("who gets it", "long", support, item, start + between + extra + end, other, giver)
            row("who gets it", "competing", support, item, f"{c} was at home. " + start + extra + end, other, c)
        # whose thing has which colour
        a, b, c = rng.sample(NAMES, 3)
        c1, c2, c3 = rng.sample(COLOURS, 3)
        thing = rng.choice(OWNED)
        asked, colour, rival = (a, c1, c2) if item % 2 == 0 else (b, c2, c1)
        start, end, again = f"{a} had a {c1} {thing}. {b} had a {c2} {thing}.", f" {asked} played with the", f" {asked} still had the {colour} {thing}."
        which = "first owner" if item % 2 == 0 else "second owner"
        for support, extra in (("alone", ""), ("restated", again)):
            row("whose colour", "plain", support, item, start + extra + end, colour, rival, asked=which)
            row("whose colour", "long", support, item, start + between + extra + end, colour, rival, asked=which)
            row("whose colour", "competing", support, item, f"{c} had a {c3} {thing}. " + start + extra + end, colour, rival, asked=which)
        # verb number
        noun, near = rng.choice(ANIMALS), rng.choice(NEAR)
        plural = item % 2
        subject, verb, rival = noun[plural], ("was", "were")[plural], ("were", "was")[plural]
        again = f"There {'were two' if plural else 'was one'} {subject}. "
        for support, extra in (("alone", ""), ("restated", again)):
            row("verb number", "plain", support, item, extra + f"The {subject}", verb, rival)
            row("verb number", "long", support, item, extra + f"The {subject} near the {near[plural]}", verb, rival)
            row("verb number", "competing", support, item, extra + f"The {subject} near the {near[1 - plural]}", verb, rival)
        # pronoun
        woman = item % 2 == 0
        name, rival_name = rng.choice(WOMEN if woman else MEN), rng.choice(MEN if woman else WOMEN)
        thing = rng.choice(OWNED)
        pronoun, rival = ("she", "he") if woman else ("he", "she")
        start, end, again = f"{name} had a {thing}.", f" {name} was happy because", f" {name} was a {'girl' if woman else 'boy'}."
        for support, extra in (("alone", ""), ("restated", again)):
            row("pronoun", "plain", support, item, start + extra + end, pronoun, rival)
            row("pronoun", "long", support, item, start + between + extra + end, pronoun, rival)
            row("pronoun", "competing", support, item, f"{rival_name} was at home. " + start + extra + end, pronoun, rival)
    return rows


def pronoun(count=80, seed=4):
    """`NAME had a THING. NAME was happy because` -> she or he. The counterfactual has a name of the other gender."""
    rng = random.Random(seed)
    rows = []
    for item in range(count):
        woman = item % 2 == 0
        name, other = rng.choice(WOMEN if woman else MEN), rng.choice(MEN if woman else WOMEN)
        thing = rng.choice(OWNED)
        text = "{n} had a {thing}. {n} was happy because"
        rows.append({"prompt": text.format(n=name, thing=thing), "counterfactual": text.format(n=other, thing=thing),
                     "answer": " she" if woman else " he", "wrong": " he" if woman else " she", "woman": int(woman), "item": item})
    return rows


def three_people(count=120, seed=5):
    """`A, B and C went to the PLACE. S gave the THING to`, and the same with a comma in place of `and`.

    Two names are left; the score is the earlier of them against the later.
    """
    rng = random.Random(seed)
    rows = []
    for item in range(count):
        names = rng.sample(NAMES, 3)
        place, thing = rng.choice(PLACES), rng.choice(THINGS)
        giver = item % 3
        left = [name for index, name in enumerate(names) if index != giver]
        text = {joined: f"{names[0]}, {names[1]}{link} {names[2]} went to the {place}. {names[giver]} gave the {thing} to"
                for joined, link in (("and", " and"), ("comma", ","))}
        for joined, other in (("and", "comma"), ("comma", "and")):  # each is the other's counterfactual: one token differs
            rows.append({"prompt": text[joined], "counterfactual": text[other], "answer": " " + left[0], "wrong": " " + left[1],
                         "giver": ("first", "second", "third")[giver], "joined": joined, "item": item})
    return rows


def readings(count=80, seed=6):
    """The same facts in four orders of sentences and names. Each order is one reading; the readings are joined afterwards."""
    rng = random.Random(seed)
    rows = []
    for item in range(count):
        a, b, c = rng.sample(NAMES, 3)
        place, thing = rng.choice(PLACES), rng.choice(THINGS)
        giver, other = (b, a) if item % 2 == 0 else (a, b)
        home, end = f"{c} was at home.", f" {giver} gave the {thing} to"
        pairs = {"as written": f"{a} and {b} went to the {place}.", "names swapped": f"{b} and {a} went to the {place}."}
        for order, pair in pairs.items():
            for where, text in (("third person first", f"{home} {pair}"), ("third person between", f"{pair} {home}")):
                rows.append({"prompt": text + end, "answer": " " + other, "wrong": " " + c, "reading": f"{where}, {order}", "item": item})
    return rows


if __name__ == "__main__":
    write("indirect-object-rows.jsonl", indirect_object())
    write("giver-rows.jsonl", giver())
    write("context-rows.jsonl", context())
    write("abilities-rows.jsonl", abilities())
    write("pronoun-rows.jsonl", pronoun())
    write("three-people-rows.jsonl", three_people())
    write("readings-rows.jsonl", readings())
