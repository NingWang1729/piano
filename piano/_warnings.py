"""
PIANO: Probabilistic Inference Autoencoder Networks for multi-Omics
Copyright (C) 2025 Ning Wang

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import os
import sys
import warnings

# The piano package folder: code in a file under it is piano's own. From this module's __file__, so it has the same
# form (absolute or relative, same symlinks) as the file names of the other piano modules' frames
PIANO_DIR = os.path.dirname(__file__)
# The command-line script is the user's entry point, so its lines count as the user's code
CLI_FILE = os.path.join(PIANO_DIR, '__main__.py')


def is_piano_frame(frame):
    """Whether frame runs code of the piano package, other than the command-line script."""
    filename = frame.f_code.co_filename
    return filename.startswith(PIANO_DIR + os.sep) and filename != CLI_FILE


def warn(message, category=UserWarning):
    """
    warnings.warn(message, category), pointing at the line of the user's code that led to the warning: the first frame
    outside PIANO and contextlib (the command-line script counts as outside).
    On Python 3.12 and later, warnings.warn(..., skip_file_prefixes=...) would do this; piano supports Python 3.11.
    """
    # Walk out from warn's caller (stacklevel 2 of warnings.warn) to the first frame outside piano, counting the
    # stacklevel; stop at the outermost frame, so the stacklevel never runs past the stack
    frame = sys._getframe(1)
    stacklevel = 2
    # A generator-based context manager inserts contextlib between PIANO and its caller.
    while frame.f_back is not None and (is_piano_frame(frame) or frame.f_globals.get("__name__") == "contextlib"):
        frame = frame.f_back
        stacklevel += 1
    warnings.warn(message, category, stacklevel=stacklevel)
