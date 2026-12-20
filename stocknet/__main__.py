"""Expose the stock explorer as the python -m stocknet command."""

from .cli import main

raise SystemExit(main())
