#!/usr/bin/env bash
# Install and start this review only as a user service on Lavos.
set -eu
cd "$(dirname "$0")/../../.."
site=${MV93_RUN:-/home/rlab/.codex/visualizations/2026/12/18/01a28962-0910-7eb2-98f3-c20a086be052/MV93_s7_tracking}
test -s "$site/peak_review/public/catalog.json"
unit=mv93-peak-review.service
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/$unit" <<EOF
[Unit]
Description=MV93 trial review on Lavos
[Service]
WorkingDirectory=$PWD
Environment=MV93_RUN=$site
Environment=REVIEW_TAIL_IP=100.88.161.67
ExecStart=$PWD/.venv/bin/python $PWD/fitting_aborts/mv93_s7_tracking/peak_review/serve.py
Restart=on-failure
UMask=0077
NoNewPrivileges=true
[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable "$unit"
systemctl --user restart "$unit"
