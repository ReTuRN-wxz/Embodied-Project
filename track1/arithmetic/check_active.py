"""Small fixtures for digital scoring and the sensor-independent decisions."""
from types import SimpleNamespace

import numpy as np

from .active import track
from .adaptive import single_hint
from .decision import Evidence, Timings, blockers, manipulations, view_option, visibility
from .geometry import recover
from .persistent import ReleaseTracker
from .border import strip, PAD
from .bench import FRONT
from .compare import paired
from .tracks import Trace
from .session_env import Session
from .session_plan import Top


def check_submit():
    # The evaluator must reject a coincidentally correct number immediately.
    def fixture():
        return SimpleNamespace(digital=True, _done=False, index=0, prompt="ABA",
                               words=("ABA","AA"), answers=["4","22"],
                               hidden={"A":"2","B":"+"})

    bad = fixture()
    assert Session.submit_digital(bad,"1+3","4",{"A":"2","B":"+"}) == ("",False)
    assert bad._done and bad.index==0
    assert not Session.submit_digital(fixture(),"2+2","4",{"A":"2"})[1]
    assert not Session.submit_digital(fixture(),"2+2","5",{"A":"2","B":"+"})[1]
    good = fixture()
    assert Session.submit_digital(good,"2+2","4",{"A":"2","B":"+"}) == ("AA",True)
    assert Session.submit_digital(good,"22","22",{"A":"2"}) == ("",True)
    try:
        Session.submit_digital(good,"22","22",{"A":"2"})
    except RuntimeError:
        pass
    else:
        raise AssertionError("Submission repeated")


def check_search():
    center = np.array([.20,.16])
    target = Top(center,1,0.,"?",0,.01)
    obstruction = Top(center+[0,.037],1,0.,"K",0,.01)
    faces = [target,obstruction]
    known = Evidence(hints=[(0,"A",.04)])
    tracks = [known,Evidence()]
    assert blockers(faces,0,[0,2]) == {1:1.}
    assert not blockers(faces,0,range(4))  # a perpendicular pinch is clear
    risks = {(i,a): (2. if i==0 else 0.) for i in range(2) for a in range(4)}

    def pick(costs, room=True):
        options = manipulations(faces,tracks,{"A"},[],risks,[room,room],costs)
        return max(options,key=lambda o:o.score)

    move = pick(Timings())
    assert move.action=="uncover" and move.index==1 and move.exposes==(0,)
    assert pick(Timings(transfer=9000)).action=="inspect"
    assert pick(Timings(),room=False).action=="inspect"
    view = view_option(2,{(0,2):.95},tracks,{"A"},Timings())
    assert view.score>move.score
    known.covered.add((2,2))
    assert view_option(2,{(0,2):.95},tracks,{"A"},Timings()).gain==0
    assert track([(target,known)],target) is known
    assert track([(target,known)],Top(center,2,0.,"?",0,.01)) is not known
    assert not known.pair()
    known.hints.append((2,"2",.06))
    assert known.pair()==("A","2")
    known.hints.append((2,"3",.04))
    assert not known.pair()

    # Synthetic camera looking from positive y at a side face.
    camera = np.array([.20,.36,.015])
    proj = np.array([[400,-320,0,35.2],[0,-240,-400,92.4],[0,-1,0,.36]])
    assert (0,1) in visibility([target],[(None,proj,camera)])
    assert (0,1) not in visibility(faces,[(None,proj,camera)])


def check_partial():
    rgb = np.full((480,640,3),200,dtype=np.uint8)
    k = np.array([[570.,0.,320.],[0.,570.,240.],[0.,0.,1.]])
    rgb[218:262,298:342] = [92,153,53]
    rgb[218:233,298:313] = [200,200,200]
    face, = list(recover(rgb,k))
    assert face.glyph=="?" and face.level==1
    assert np.linalg.norm(face.xy-[.260,.197])<.002
    # The holding arms expose their opposite sides in opposite orders.
    assert single_hint([(1,"F",.05)],False,1)==("F",0)
    assert single_hint([(1,"F",.05)],True,1)==("F",1)
    assert single_hint([(1,"F",.05)],True,3)==("F",0)
    assert single_hint([(1,"F",.05),(1,"P",.07)],False,1) is None
    assert single_hint([(1,"F",.22)],True,1) is None
    assert single_hint([(1,"F",.05)],True,0) is None


def check_release():
    tracker = ReleaseTracker()
    color = np.array([92.,153.,53.])
    origin = np.array([.26,.197])
    node = Trace(origin,color/np.linalg.norm(color),1)
    tracker.nodes = [node]
    tracker.current = [node]
    tracker.update(0,0.,origin+[.035,0.],["X",None],False,False)
    assert node.letter=="X" and not node.done
    rgb = np.full((480,640,3),color,dtype=np.uint8)
    k = np.array([[570.,0.,320.],[0.,570.,240.],[0.,0.,1.]])
    face = Top(origin,1,0.,"?",0,.01)
    tracker.associate(rgb,k,[face])
    assert tracker.current[0] is node and not node.staged
    tracker.associate(rgb,k,[Top(origin+[.055,0.],1,0.,"?",0,.01)])
    assert tracker.current[0] is not node


def check_border():
    # A virtual downward-facing wrist sees one cube outside the front image.
    k = np.array([[570.,0.,327.],[0.,570.,261.],[0.,0.,1.]])
    rgb = np.zeros((480,640,3),dtype=np.uint8)
    rgb[195:285,275:365] = [92,153,53]
    eye = np.array([.061,.179,.22])
    rotation = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
    wrist = np.array([[570.,0.,320.],[0.,570.,240.],[0.,0.,1.]])
    projection = wrist@np.column_stack([rotation,-rotation@eye])
    assert (eye[0]-FRONT[0])*570/(FRONT[2]-.03)+261<0
    tile = strip([(rgb,projection,eye)],k)
    k[1,2] += PAD
    face, = recover(tile,k,single_layer=True)
    assert face.level==1 and np.linalg.norm(face.xy-eye[:2])<.001


def check_compare():
    a = dict(seed=10,sequence=0,capped_ticks=16000)
    b = dict(seed=20,sequence=1,capped_ticks=4000)
    c = dict(seed=10,sequence=1,capped_ticks=7000)
    result = paired([a,b],[b,c])
    assert result["wins"]==1 and result["losses"]==0
    assert result["time_s"]==-150 and result["success_pp"]==50


if __name__ == "__main__":
    check_submit()
    check_search()
    check_partial()
    check_release()
    check_border()
    check_compare()
    print("Digital scoring, occlusion, timing, tracking and evidence checks passed")
