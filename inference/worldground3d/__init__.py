"""Use this checkout from the inference directory shown in the model card."""

from pathlib import Path
import sys

_checkout = Path(__file__).resolve().parents[2]
if str(_checkout) not in sys.path:
    sys.path.insert(0, str(_checkout))
__path__ = [str(_checkout / "worldground3d")]

from ._api import __all__, __getattr__
