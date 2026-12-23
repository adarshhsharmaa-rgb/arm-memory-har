"""Shapes and packing options shared by the trainer and standalone replay."""

WIDTHS = {"XS": (8, 16), "S": (16, 24), "M": (24, 32), "L": (32, 48)}
LAYERS = ("dw1", "pw1", "dw2", "pw2", "rdw", "rpw", "fc1", "out")
MASKS = {"I8": (8, 8, 8), "MIX": (4, 6, 8), "LOW": (4, 4, 4)}
