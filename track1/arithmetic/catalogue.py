"""Exploratory control with the same action model and an inventory-wide goal."""
from contextlib import contextmanager
from string import ascii_uppercase

from .access import Access


class Catalogue(Access):
    """Rank every unknown letter as a target. Submit a prompt as soon as possible.

    Only detection bookkeeping and option selection use the inventory goal.
    The actual prompt, memory, stopping test and clock are identical to Access.
    """
    @contextmanager
    def inventory(self):
        prompt = self.word
        self.word = ascii_uppercase
        try:
            yield set(ascii_uppercase)-self.memory.keys()
        finally:
            self.word = prompt

    def refresh(self):
        with self.inventory():
            super().refresh()

    def plan_action(self,missing,views_left):
        with self.inventory() as unknown:
            return super().plan_action(unknown,views_left)
