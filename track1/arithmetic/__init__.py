"""Physical, online word arithmetic with double-sided blocks."""
from collections import Counter
import operator
import re

import numpy as np


# Cell IDs are spatial addresses. They carry no information about the inventory.
BANK = tuple(range(8))
SLOTS = (8, 9)
TURN = 10
XY = np.array([(x, y) for x in (.16, .224) for y in (-.083, -.021, .041, .103)]
              + [(.289, -.082), (.289, .105), (.305, .021)])
OPS = {"+": operator.add, "-": operator.sub, "×": operator.mul, "÷": operator.floordiv,
       ">": operator.gt, "=": operator.eq}


def calculate(expression):
    """One integer or one binary operation. Boolean answers use a single digit."""
    match = re.fullmatch(r"([0-9]+)(?:([+×÷>=-])([0-9]+))?", expression)
    if not match:
        raise ValueError("invalid expression")
    left, op, right = match.groups()
    if op is None:
        return str(int(left))
    a, b = int(left), int(right)
    if op == "÷" and (not b or a % b):
        raise ValueError("division must be exact")
    return str(int(OPS[op](a, b)))


def feasible(words, mapping):
    inventory = Counter(mapping.values())
    for word in words:
        try:
            answer = calculate("".join(mapping[c] for c in word))
        except ValueError:
            return False
        if len(answer) > len(SLOTS) or not answer.isdecimal() or Counter(answer) - inventory:
            return False
    return True
