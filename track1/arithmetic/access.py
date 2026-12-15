"""Plan one step of clearance for uncertain or previously missed faces."""
from dataclasses import replace
import numpy as np

from .active import for_arm
from .decision import Option, blockers, grasp_turns
from .persistent import Persistent


class Access(Persistent):
    def extra_clearances(self,missing,risks,stages):
        """Value a free approach even if the hidden letter is still unknown."""
        potential = {}
        for i,(face,t) in enumerate(self.previous):
            known = t.marks | {face.glyph}
            if known & missing or t.inspected or any(k.isalpha() for k in known):
                continue
            turns = grasp_turns(t)
            risk = min(risks[i,j] for j in turns)
            if risk<.52 or face.level>1:
                continue
            node = self.tracker.current[i]
            gain = .42 + .28*min(2.,risk) + .30*bool(node.failures)
            for j,weight in blockers(self.faces,i,turns).items():
                potential.setdefault(j,{})[i] = weight*gain
        for j,opened in potential.items():
            other,t = self.previous[j]
            node = self.tracker.current[j]
            if node.failures or {other.glyph} & missing or t.marks & missing:
                continue
            if not (t.inspected or any(ch.isalpha() for ch in {other.glyph}|t.marks)):
                continue
            for left in (False,True):
                if not stages[left] or np.linalg.norm(for_arm(other.xy,left))>.34:
                    continue
                for turn in range(4):
                    if (left,turn) in t.attempts or risks[j,turn]>.52:
                        continue
                    yield Option("uncover",j,sum(opened.values()),risks[j,turn],
                                 self.timings.transfer,left,turn,tuple(opened))

    def rank(self,options):
        ranked = []
        for p in super().rank(options):
            if p.action=="inspect":
                # Defer crowded approaches, especially after a missed grip.
                if p.risk>.85:
                    p = replace(p,risk=p.risk*1.65)
                node = self.tracker.current[p.index]
                if node.failures and p.risk>1.3:
                    p = replace(p,gain=.48*p.gain)
            ranked.append(p)
        return sorted(ranked,key=lambda p:-p.score)
