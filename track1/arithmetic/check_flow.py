"""CPU-only controller invariants for flow, including uncertain re-reads."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from .bench import LEFT_PARK
from track1.spell import PARK
from .compact import Compact, clear_transit, ready_pose
from .flow import Flow, Parked, Rescue, Swift, corridor
from .recheck import Recheck, offset_view
from .session import SEARCH


def test_motion():
    home = np.r_[LEFT_PARK,PARK]
    ready = ready_pose(home)
    assert not np.shares_memory(ready,home)
    assert ready[0]<0<ready[6] and abs(ready[0])<abs(home[0])
    for left in (True,False):
        for turn in (0,1):
            view = offset_view(home,left,turn)
            assert np.flatnonzero(view!=home).tolist()==[10 if left else 4]
    tip = np.eye(4)
    tip[2,2] = -1.
    arm = SimpleNamespace(_tip_transform=lambda q:tip)
    assert not clear_transit(arm,home,ready)
    tip[2,3] = .13
    assert clear_transit(arm,home,ready)
    c = Compact.__new__(Compact)
    c.arm,c.park,c.command = arm,ready,home.copy()
    c.faces,c.rate = [],np.full(12,.05)
    assert not clear_transit(arm,home,ready,[SimpleNamespace(level=4,xy=np.zeros(2))])
    c.in_survey,c.deferred = True,False
    c.event = lambda *args,**kwargs:None
    with patch("track1.arithmetic.adaptive.Adaptive.travel") as travel:
        c.travel(home,ready,70,20)
        assert c.deferred and travel.call_count==0
        c.in_survey = False
        c.travel(ready,home*.75,70,20)
        assert not c.deferred and travel.call_count==1
        c.deferred = True
        tip[2,3] = 0.
        c.travel(ready,home*.75,70,20)
        assert not c.deferred and travel.call_count==3
    control = Parked.__new__(Parked)
    control.in_survey,control.park = True,home
    with patch("track1.arithmetic.adaptive.Adaptive.travel") as travel:
        control.travel(ready,home,70,20)
        travel.assert_called_once_with(ready,home,70,20)
    assert SEARCH["parked"] is Parked


def test_read():
    c = Recheck.__new__(Recheck)
    c.memory,c.extra_reads = {},0
    c.event = lambda *args,**kwargs:None
    c.cameras = lambda name:{name:np.zeros((4,4,3),np.uint8)}
    c.joints = np.r_[LEFT_PARK,PARK]
    c.move = lambda q,steps:None
    option = SimpleNamespace(face=SimpleNamespace(glyph="?"),left=True)
    poses = [c.joints,c.joints]
    for reads,expected in [(("B","B"),"B"),(("B","C"),None),(("1","1"),None)]:
        with patch("track1.arithmetic.recheck.held_side",side_effect=reads):
            result = c.reinspect(option,["1",None],poses,[],None,lambda:True)
        assert result==["1",expected] and not c.memory
    c.extra_reads = 18
    assert c.reinspect(option,["1",None],poses,[],None,lambda:True)==["1",None]


def test_recovery():
    start = np.array([.21,.17])
    d = np.array([0.,1.])
    assert corridor(start,d,[])
    assert not corridor(start,d,[SimpleNamespace(xy=start+.05*d)])
    assert not corridor(np.array([.2,.335]),d,[])
    c = Flow.__new__(Flow)
    c.visits = 0
    c.tile = None
    c.views = [None]*4
    c.timings = SimpleNamespace(view=125)
    c.recovered = [start]*3
    assert c.recovery({"G"},True)[0].action=="view"
    assert c.recovery({"G"},False) is None
    c.visits = 1
    assert c.recovery({"G"},True)[0].action=="view"
    c.tile = np.zeros((1,1,3))
    assert c.recovery({"G"},True) is None
    c.tile,c.visits = None,2
    assert c.recovery({"G"},True) is None
    c.recovered = []
    face = SimpleNamespace(xy=start,yaw=0.)
    track = SimpleNamespace(inspected=False,attempts={(True,0)},hints=[],axis=None)
    c.previous,c.faces = [(face,track)],[face]
    c.visible_letter = lambda index:"G"
    c.tracker = SimpleNamespace(current=[SimpleNamespace(failures=[0.])])
    c.rgb,c.k,c.timings = None,None,SimpleNamespace(both=440)
    c.approach = lambda p,f:[p.turn]
    with patch("track1.arithmetic.flow.clearance",return_value=.12):
        assert c.alternate_grasp({"H"}) is None
        choice,_ = c.alternate_grasp({"G"})
        assert choice.action=="inspect" and choice.turn!=0
        assert c.alternate_grasp({"G"}) is None
    assert SEARCH["flow"] is Flow
    assert SEARCH["swift"] is Swift and SEARCH["rescue"] is Rescue
    rescue = Rescue.__new__(Rescue)
    rescue.__dict__.update(vars(c))
    rescue.recovered = [start+.08*d]*3
    track.inspected = True
    with patch("track1.arithmetic.flow.clearance",return_value=2.):
        assert rescue.recovery({"G"},False) is None
    with patch("track1.arithmetic.flow.clearance",return_value=.12):
        assert rescue.recovery({"H"},False) is None
        assert rescue.alternate_grasp({"G"}) is None
        assert rescue.recovery({"G"},False)[0].action=="inspect"
        assert rescue.recovery({"G"},False) is None
        rescue.recovered = [start+.08*d]*9
        assert rescue.recovery({"G"},False) is None


if __name__=="__main__":
    test_motion()
    test_read()
    test_recovery()
    print("Transition, wrist consistency, fallback budget and clearance checks passed")
