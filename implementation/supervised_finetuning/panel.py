"""Reconstruct the mask against the natural sequence before C43A."""

from implementation.runtime import AA, NATURAL_CREILOV, WT, check


def panel(frame):
    frame = frame.copy()
    for s in frame.Sequence:
        check(
            len(s) == len(WT)
            and set(s) <= set(AA)
            and sum(x != y for x, y in zip(WT, s)) == 5,
            "Invalid five-mutant",
        )
    frame["Masked_Sequence"] = [
        "".join(b if b == a else "<mask>" for a, b in zip(NATURAL_CREILOV, s))
        for s in frame.Sequence
    ]
    return frame
