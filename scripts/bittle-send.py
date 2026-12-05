"""Send OpenCat commands to a Bittle over Bluetooth and print what it answers.

    uv run flybrain-bittle ble-run -- uv run python scripts/bittle-send.py BittleCD kup
    uv run flybrain-bittle ble-run -- uv run python scripts/bittle-send.py BittleCD khi kwkF d

Each command after the robot's name is sent in turn, two seconds apart (--gap). The robot is
left as the last command put it: end with "d" to lay it down. Common commands: kup (stand),
ksit, khi (wave), kwkF (walk forward), kwkL / kwkR, kbk (back), kvtL / kvtR (turn on the spot),
kbalance, d (rest), ? (identify), P (battery voltage).
"""

import argparse
import time

from flybrain_edge.bittle.robot import Bittle
from flybrain_edge.bittle.transport import BleTransport

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
ap.add_argument("name", help="the robot's Bluetooth name, or part of it, e.g. BittleCD")
ap.add_argument("commands", nargs="+", help="OpenCat commands, e.g. kup khi d")
ap.add_argument("--gap", type=float, default=2.0, help="seconds between commands")
a = ap.parse_args()

bot = Bittle(BleTransport(name=a.name))
bot.connect()
print(f"connected to {bot.transport.description}", flush=True)
try:
    for cmd in a.commands:
        print(f"> {cmd}", flush=True)
        n = len(bot.recent_lines)
        bot.transport.write((cmd + "\n").encode())
        time.sleep(a.gap)
        for _, line in list(bot.recent_lines)[n:]:
            if line.strip():
                print(f"  {line}", flush=True)
finally:
    bot.close(rest=False)
