#!/usr/bin/env python3
import sys
from run_six_models import main

if __name__ == "__main__":
    if "--models" not in sys.argv:
        sys.argv.extend(["--models", "alphaqcm"])
    main()
