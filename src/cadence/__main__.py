"""``python -m cadence <dev|start|console|download-files>`` runs the LiveKit worker;
``python -m cadence doctor [--live]`` checks the provider setup."""

import sys

from .agent import main

if __name__ == "__main__":  # the guard matters: worker processes re-import the main module
    if sys.argv[1:2] == ["doctor"]:
        from .doctor import main as doctor_main

        raise SystemExit(doctor_main(sys.argv[2:]))
    main()
