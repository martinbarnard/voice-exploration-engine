"""Library logging goes to stderr so stdout stays clean for scripted callers."""

import functools
import sys

log = functools.partial(print, file=sys.stderr, flush=True)
