#!/usr/bin/env bash
# One-time setup of an Ubuntu server for the site AND its weekly data update (see deploy/README.md).
# Run in the project folder on the server (the one with manage.py), as the user that will run the site.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip poppler-utils chromium-browser \
    || sudo apt-get install -y python3 python3-venv python3-pip poppler-utils chromium
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt gunicorn
[ -f .env ] || { cp .env.example .env; chmod 600 .env; echo "fill .env (DJANGO_SECRET_KEY, DJANGO_DEBUG=0, DJANGO_ALLOWED_HOSTS, keys)"; }
.venv/bin/python manage.py migrate
.venv/bin/python manage.py collectstatic --noinput

mkdir -p ~/.config/systemd/user
# the site: gunicorn on 127.0.0.1:8000 (put a web server with HTTPS in front, README)
cat > ~/.config/systemd/user/bourse-web.service <<UNIT
[Unit]
Description=Bourse web site (Django, gunicorn)
[Service]
WorkingDirectory=$PWD
ExecStart=$PWD/.venv/bin/gunicorn bourse_web.wsgi -w 2 --timeout 180 -b 127.0.0.1:8000
Restart=always
[Install]
WantedBy=default.target
UNIT
# the weekly data update (python manage.py ownership_update), Saturday 07:00, caught up after a reboot
cat > ~/.config/systemd/user/ownership-update.service <<UNIT
[Unit]
Description=Weekly data update of the ownership app
[Service]
Type=oneshot
WorkingDirectory=$PWD
Environment=PATH=$PWD/.venv/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=$PWD/.venv/bin/python manage.py ownership_update
TimeoutStartSec=20h
UNIT
cat > ~/.config/systemd/user/ownership-update.timer <<UNIT
[Unit]
Description=Weekly data update of the ownership app
[Timer]
OnCalendar=Sat 07:00
Persistent=true
[Install]
WantedBy=timers.target
UNIT
sudo loginctl enable-linger "$USER"        # services run without anyone logged in
systemctl --user daemon-reload
systemctl --user enable --now bourse-web.service ownership-update.timer
systemctl --user list-timers | grep ownership || true
echo "ready. Copy the data from the owner's machine (deploy/copy_collector_data.sh), then: python manage.py createsuperuser"
