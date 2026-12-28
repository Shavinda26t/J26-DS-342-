"""PyInstaller entry point (the package uses relative imports)."""

import sys

from hdd_collector.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
