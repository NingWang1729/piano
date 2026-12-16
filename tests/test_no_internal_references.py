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

# Tests that the repository's public text holds no internal references: no issue-tracker keys and no absolute paths
# of the machines the package was developed on. They read the README, the CHANGELOG, docs/, the example script, and
# the source files under piano/ and tests/, found from this file's location, so they need no git checkout. The
# Dockerfile, pyproject.toml, and requirements files are not scanned here; a private check covers every tracked file.

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Issue-tracker keys look like a capitalized project code, a hyphen, and a number, not glued to a preceding letter.
# The pattern is written so that it does not match itself.
ISSUE_KEY = re.compile(r'(?<![A-Za-z])[A-Z][A-Z\d]{1,9}-\d+\b')

# Standard names of the same shape (an encoding, a hash, a date format, and the license, from "GPL-3.0") are not keys
ALLOWED_KEY_LIKE_TOKENS = frozenset({'UTF-8', 'SHA-256', 'ISO-8601', 'GPL-3'})

# Generic prefixes of absolute paths on shared machines, each with the rest of the path up to a space or a quote. A
# prefix inside a longer path or a URL does not count. The prefixes are built from their parts so that this file does
# not match its own patterns.
INTERNAL_PATH = re.compile(
    r'(?<![\w./~:-])(?:' + '|'.join(re.escape('/' + part + '/') for part in ('mnt', 'scratch', 'usr/people', 'home'))
    + r')[^\s\'"`)]*'
)


def _public_text_paths():
    """Returns the files of the repository's public text: the top-level docs and example script, and the sources."""
    paths = [REPO_ROOT / 'README.md', REPO_ROOT / 'CHANGELOG.md', REPO_ROOT / 'run_piano_integration.py']
    paths += sorted((REPO_ROOT / 'docs').rglob('*.md'))

    # Under piano/ and tests/, source files only, by suffix, so that local logs and outputs are not scanned
    for folder in ('piano', 'tests'):
        paths += sorted(path for suffix in ('*.py', '*.sh') for path in (REPO_ROOT / folder).rglob(suffix))
    return paths


def public_text_lines():
    """Yields (path relative to the repository, line number, line) for every line of the repository's public text."""
    for path in _public_text_paths():
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
            yield path.relative_to(REPO_ROOT).as_posix(), number, line


def test_public_text_has_no_issue_tracker_keys():
    found = [f'{path}:{number}: {key}' for path, number, line in public_text_lines()
             for key in ISSUE_KEY.findall(line) if key not in ALLOWED_KEY_LIKE_TOKENS]
    assert not found, 'Issue-tracker keys in public text:\n' + '\n'.join(found)


def test_public_text_has_no_internal_paths():
    found = [f'{path}:{number}: {match}' for path, number, line in public_text_lines()
             for match in INTERNAL_PATH.findall(line)]
    assert not found, 'Absolute internal paths in public text:\n' + '\n'.join(found)
