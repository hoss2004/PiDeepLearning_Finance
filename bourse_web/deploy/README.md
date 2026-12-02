# Putting the site on a server

The server runs the site (gunicorn) and, every Saturday, its data update (`python manage.py ownership_update`: the
ownership app's collector, README of the project). **Not done yet: it needs an account in the owner's name** (and the
provider's terms change: check them when you sign up).

## Which free server
| Option | Fits? | Why |
|---|---|---|
| **Oracle Cloud "Always Free" Arm VM** (up to 4 cores, 24 GB RAM, 200 GB disk) | **Yes, recommended** | Always on, enough disk for the collector's 13 GB + growth, enough memory for the graph build and several visitors; Ubuntu with Python, `pdftotext`, Chromium. Sign-up asks for a payment card (identity check; the free tier is not charged) |
| Google Cloud free e2-micro (1 GB RAM, 30 GB disk) | No | Too little memory for the graph build and the pages (~400 MB per web process) |
| GitHub Actions (free minutes) | No | No disk that persists between runs, 6-hour job limit, no web site |
| Hugging Face Spaces / Render free tiers | No | Machines sleep, no weekly timer, small disk |

The AI reading of new documents stays on Kaggle (the server only starts it and imports the results): no GPU needed.

## Steps
1. On the server (Ubuntu 22.04 or later): clone the repository, then `bash deploy/setup_server.sh`: system tools,
   Python environment, database, the site as a service (`bourse-web`, on 127.0.0.1:8000) and the weekly update timer
   (`ownership-update.timer`, Saturday 07:00, caught up after a reboot).
2. From the data owner's machine, in the project: `SERVER=ubuntu@<address> bash deploy/copy_collector_data.sh`: the
   collector's working folder (13 GB, resumable folder by folder), the data folder, the RNE company list and the keys.
3. On the server: fill `.env` (`DJANGO_DEBUG=0`, `DJANGO_SECRET_KEY`, `DJANGO_ALLOWED_HOSTS=<domain>`,
   `DJANGO_CSRF_TRUSTED_ORIGINS=https://<domain>`, the keys from `.env.from_owner`), then
   `systemctl --user restart bourse-web` and `python manage.py createsuperuser` (the operator: staff account).
4. HTTPS: a web server in front of gunicorn, e.g. Caddy (`sudo apt install caddy`, `/etc/caddy/Caddyfile`:
   `<domain> { reverse_proxy 127.0.0.1:8000 }`; it gets the certificate by itself).
5. Check: `systemctl --user list-timers` (next update), the "Data updates" page (staff), logs in
   `data/collector/logs/`.
