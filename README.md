# Stratum
A free voxel sandbox for Linux.

## Run the launcher
Debian/Ubuntu/Mint: `sudo apt install python3-tk python3-venv`
(Arch: `sudo pacman -S python tk`, Fedora: `sudo dnf install python3-tkinter`)

    python3 launcher.py

## Publish a version
1. Make a public GitHub repo and upload all these files to its root.
2. Releases > Draft a new release > tag `v1.0` > Publish.
3. Put `yourname/stratum` in the launcher, press Refresh, then Install / Play.

For an update, change the code (and `VERSION` in game.py), then publish tag `v1.1`.

## Controls
WASD move, Shift sprint, Space jump, left click break, right click place,
1-7 or wheel to pick a block, Esc frees the mouse. The world saves on quit
and is shared by all versions.
