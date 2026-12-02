"""Numbers from environment variables: a value that does not parse, or lies outside its range, gives one warning
and the default (a typo must not make the first decode raise from inside an import)."""
import math
import os
import warnings


def num(name, default, kind=int, lo=None, hi=None):
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    try:
        x = kind(v)
        if isinstance(x, float) and not math.isfinite(x):
            raise ValueError("not a finite number")
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            raise ValueError(f"outside [{lo}, {hi}]")
        return x
    except (ValueError, OverflowError, TypeError) as e:
        warnings.warn(f"exact_jpeg2000_metal: {name}={v!r} ignored ({e}); using {default}", RuntimeWarning,
                      stacklevel=2)
        return default
