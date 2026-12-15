"""CPU-only regression checks for the four-digit task."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import numpy as np

from .digit_policy import Digits, Inventory, normalize_table
from .digit_schedule import BANDS, draw, eligible, load
from .geometry import decode
from .motion import templates
from .oriented import resolve
from .bench import FRONT
from .registered import Registered, overhead_patch
from .retry import discount
from .session_plan import Top


def fixture(char,turn):
    # Row direction in the holding hand, for four in-plane rotations.
    axes = np.array([[0,1,0],[-1,0,0],[0,-1,0],[1,0,0]])
    image = np.rot90(templates()[char].reshape(25,25),-turn)
    names,cost = decode([np.rot90(image,k) for k in range(4)])
    return names,cost,axes


def test_orientation():
    for turn in range(4):
        for digit in ("6","9"):
            # Use the same letter for either digit. An inventory lookup
            # could not pass both tests.
            assert resolve("G",fixture("G",turn),fixture(digit,(turn+2)%4))==digit
            assert resolve("Z",fixture("Z",turn),fixture(digit,(turn+2)%4)) is None
        assert resolve("G",fixture("G",turn),fixture("3",turn)) is None


def test_registered():
    assert discount([],False,0.)==1.
    history = [(False,0.)]
    assert 0<discount(history,False,2*np.pi)<discount(history,False,np.pi)
    assert discount(history,False,np.pi)<discount(history,True,0.)
    assert discount(history*4,False,0.)<discount(history,False,0.)
    agent = Registered.__new__(Registered)
    agent.memory = {}
    assert not agent.compatible("G","69") and not agent.compatible("69","J")
    assert agent.compatible("G","9")
    # A calibrated synthetic top at exactly one pixel per millimetre.
    f = 1000*(FRONT[2]-.03)
    k = np.array([[f,0.,12.5],[0.,f,12.5],[0.,0.,1.]])
    hand = np.array([[0.,-1,0],[1.,0,0],[0.,0,1.]])
    for glyph in ("G","6","9"):
        face = Top(FRONT[:2],1,0.,glyph if glyph=="G" else "69",0,0.)
        for turn in range(4):
            tile = np.rot90(templates()[glyph].reshape(25,25),turn)
            image = np.repeat(tile[:,:,None],3,axis=2)
            names,cost,directions = overhead_patch(face,image,k,hand)
            idx = cost[:,names.index(glyph)].argmin()
            down = np.linalg.matrix_power(hand,turn)[:,0]
            assert np.allclose(directions[idx],down@hand)


def test_digits():
    c = Digits.__new__(Digits)
    c.event = lambda *args,**kwargs:None
    c.word = "DEED"
    c.memory = {"E":"7","D":"9"}
    c.report_answer()
    assert c.answer=="9779"
    inv = Inventory.__new__(Inventory)
    inv.word,inv.memory = "HIDE",{"D":"9"}
    with inv.inventory() as unknown:
        assert "Z" in unknown and "D" not in unknown
    assert inv.word=="HIDE"
    assert eligible("HIDE") and eligible("SEES")
    assert all(not eligible(w) for w in ("HUNT","OPEN","AGED","HID","IDEAS","hide"))


def test_schedule():
    trials = list(draw())
    assert len(trials)==120 and trials==list(draw()) and trials!=list(draw(seed=2))
    for band in BANDS:
        assert sum(row["band"]==band for row in trials)==40
    for i in range(0,len(trials),3):
        assert len({r["word1"] for r in trials[i:i+3]})==1
    with TemporaryDirectory() as root:
        path = Path(root)/"schedule.csv"
        with path.open("w",newline="",encoding="utf-8") as out:
            writer = csv.DictWriter(out,fieldnames=list(trials[0]))
            writer.writeheader()
            writer.writerows(trials)
        assert len(load(path))==120
        with path.open("a",encoding="utf-8") as out:
            out.write("2000,5-6,6,HUTS,SEES,GETS\n")
        try:
            load(path)
        except ValueError:
            pass
        else:
            raise AssertionError("Duplicate seed accepted")


def test_light():
    normal = np.full((100,100,3),[207,208,204],dtype=np.uint8)
    normal[20:44,20:44] = [112,192,65]
    assert normalize_table(normal) is normal
    for scale in (.70,.85,1.12):
        dim = np.rint(scale*normal).astype(np.uint8)
        diff = normalize_table(dim).astype(float)-normal
        assert np.abs(diff).max()<=2
    uncalibrated = np.full_like(normal,[200,20,30])
    assert normalize_table(uncalibrated) is uncalibrated


if __name__=="__main__":
    test_orientation()
    test_registered()
    test_digits()
    test_schedule()
    test_light()
    print("Orientation, digit answers, independent schedules and exposure checks passed")
