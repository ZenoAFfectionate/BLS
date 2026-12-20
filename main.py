#!/usr/bin/env python
"""Main training & evaluation script for BLS / ARBN.

The implementation lives under :mod:`src.trainer`; this file is a thin CLI
entry point kept for backward compatibility with existing commands.
"""

from src.trainer.cli import main

if __name__ == "__main__":
    main()
