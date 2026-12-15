"""Reserve the near camera extension for late recovery."""
from .border import Border
from .decision import Timings


class Reserve(Border):
    edge_after = 26
    edge_visits = 1


class Tempo(Reserve):
    """Shorter settled holds. Retain the simulator's target-rate constraints."""
    move_margin = 5
    min_hold = 13
    travel_margin = 1.025
    travel_hold = 6

    def __init__(self,*args,**kwargs):
        kwargs.setdefault("timings", Timings(view=114,inspect=328,both=383,transfer=234))
        super().__init__(*args,**kwargs)
