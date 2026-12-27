#!/bin/bash
# contain.sh CMD...: CMD as pid 1 of a fresh PID namespace; when it ends, the kernel ends every process left in it.
exec unshare --pid --fork --kill-child --mount-proc -- "$@"
