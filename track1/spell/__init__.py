"""Shared alphabet, prompt grammar and board geometry for SO-101 spelling."""

import numpy as np

# Seven rows of five bits. The same stencil is used for rendering and reading.
FONT = {
    "A": [14,17,17,31,17,17,17], "B": [30,17,17,30,17,17,30],
    "C": [15,16,16,16,16,16,15], "D": [30,17,17,17,17,17,30],
    "E": [31,16,16,30,16,16,31], "F": [31,16,16,30,16,16,16],
    "G": [15,16,16,23,17,17,15], "H": [17,17,17,31,17,17,17],
    "L": [16,16,16,16,16,16,31], "M": [17,27,21,21,17,17,17],
    "N": [17,25,25,21,19,19,17], "O": [14,17,17,17,17,17,14],
    "P": [30,17,17,30,16,16,16], "R": [30,17,17,30,20,18,17],
    "S": [15,16,16,14,1,1,30], "T": [31,4,4,4,4,4,4],
    "U": [17,17,17,17,17,17,14], "X": [17,17,10,4,10,17,17],
}
PAIRS = (("CAT", "CAR"), ("SUN", "RUN"), ("HAT", "HAM"), ("DOG", "LOG"),
         ("PEN", "HEN"), ("CUP", "CUB"), ("FOX", "BOX"), ("MAP", "CAP"))
WORDS = tuple(word for pair in PAIRS for word in pair)
TRANSFER = (("BAT", "BAG"), ("RED", "BED"), ("MUG", "RUG"), ("FUN", "FAN"))
ANAGRAMS = (("STOP", "POST"), ("EAST", "SEAT"), ("CARE", "RACE"), ("NOTE", "TONE"),
            ("BEAR", "BARE"), ("HEAT", "HATE"), ("LAMP", "PALM"), ("SALT", "LAST"))
INFER = "Find the word using all three blocks."
GOALS = np.array([[.278, y] for y in (-.060, 0., .060)])
FOUR_GOALS = np.array([[.278, y] for y in (-.084, -.028, .028, .084)])
PITCH = .0033
PARK = np.array([1.25, -.45, .55, .55, 0., 1.], dtype=np.float32)


def stencil(letter):
    return (np.array(FONT[letter])[:, None] >> np.arange(4, -1, -1)) & 1
