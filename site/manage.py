#!/usr/bin/env python
"""InvestIQ (Django). Lancement :  python site/manage.py runserver 8600  puis http://127.0.0.1:8600"""
import os
import sys
import warnings
from pathlib import Path


def main():
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "investiq_site.settings")
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
