#!/bin/sh
# Runs in the container under a lock so that two terminals can enter together.
set -eu

account_name=$1
account_uid=$2
group_name=$3
group_gid=$4

if ! getent group "$group_gid" >/dev/null; then
    groupadd --gid "$group_gid" -- "$group_name"
fi

if ! getent passwd "$account_uid" >/dev/null; then
    useradd --uid "$account_uid" --gid "$group_gid" --no-log-init \
        --create-home --home-dir "/home/$account_name" --shell /bin/bash -- "$account_name"
fi

getent passwd "$account_uid"
