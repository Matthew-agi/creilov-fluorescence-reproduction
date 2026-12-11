"""Ordered lookup used by the pinned scripts (the only torchtext operation)."""


class vocab:
    def __init__(self, entries):
        self.ids = {token: i for i, token in enumerate(entries)}
        self.default = None

    def set_default_index(self, value):
        self.default = value

    def __call__(self, tokens):
        return [self.ids.get(t, self.default) for t in tokens]
