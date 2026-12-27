#!/bin/bash
# probe C: run inside contain.sh, at the top of a clone. No network (loopback up), a bare environment,
# a HOME below a file (no home can exist there), and at most 256 open files.
S=/root/bt
unshare -rn /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin CI=true L="$L" HOME="$S/layout.sh/none" \
  bash -c 'python3 /root/bt/lo-up.py || { echo "NOT PERFORMED: loopback could not be brought up"; exit 2; }
    command -v curl > /dev/null || { echo "NOT PERFORMED: no curl for the control"; exit 2; }
    if curl -sS --max-time 5 https://pypi.org/ > /dev/null 2>&1; then echo "NOT PERFORMED: the network is reachable"; exit 2; fi
    python3 -c "import socket; s=socket.socket(); s.bind((\"127.0.0.1\", 0)); s.listen(); print(\"loopback ok\")" || exit 2
    echo "offline, bare environment: $(env | sort | tr "\n" " ")"
    ulimit -n 256 && echo "open files limit $(ulimit -n)" && exec /root/bt/gate.sh'
