"""Small deterministic tests for the exploration planner and RGB decoder."""
from types import SimpleNamespace

import numpy as np

from track1.spell.paint import FACE_GRID
from .explore import Explorer, clearance
from .explore_vision import classify, held_side, same_paint
from .motion import templates
from .session_plan import Top


def main():
    rgb = np.zeros((480,640,3), dtype=np.uint8)
    k = np.array([[570.,0.,327.],[0.,570.,261.],[0.,0.,1.]])
    assert held_side(rgb) is None
    for glyph in "HUNT47":
        patch = templates()[glyph].reshape(25,25)
        patch = np.repeat(patch[:,:,None], 3, axis=2)
        assert patch.size == 3*FACE_GRID.shape[1]
        for turn in range(4):
            assert classify(np.rot90(patch, turn))[0] == glyph

    xy = np.array([.214,.134])
    high = Top(xy,2,0.,"T",0,.05)
    low = Top(xy,1,0.,"T",0,.05)
    neighbour = Top(xy+[0,.041],1,0.,"A",0,.05)
    assert clearance(rgb,k,low,0,[neighbour]) > clearance(rgb,k,low,np.pi/2,[neighbour])
    paint = np.full_like(rgb,[225,33,44])
    assert same_paint(paint,k,low,np.full_like(rgb,[175,28,34]))
    assert not same_paint(paint,k,low,np.full_like(rgb,[235,85,36]))
    assert not same_paint(paint,k,low,rgb)
    arm = SimpleNamespace(pinch=lambda *args: [True])
    agent = Explorer(arm,k,None,None,None,None,"explore")
    agent.rgb,agent.views,agent.sightings = rgb,[],[]
    agent.board = {0:high, 1:Top(np.array([.155,.09]),1,0.,"2",0,.02)}
    agent.tried = []
    chosen,_ = agent.plan("HUNT")
    assert chosen.face is high
    agent.tried.append((xy,2,"T"))
    assert agent.plan("HUNT")[0].face.glyph == "2"
    agent.board[0] = low
    assert agent.plan("HUNT")[0].face is low
    assert not agent.compatible("A","B") and not agent.compatible("5",None)
    agent.remember("T","3")
    assert agent.compatible("3","T") and not agent.compatible("T","4")
    print("Rotation, empty frame, clearance, choice, lower layer and memory checks passed")


if __name__ == "__main__":
    main()
