"""Use the existing Bittle link for passive camera and on-board rescue decisions."""

import re
from threading import Event

REPLY = re.compile(rb"@FR (help|reset|invalid|unavailable|[0-9a-f] [WFLRB]);")
ACTIONS = {"W": "wait", "F": "forward", "L": "left", "R": "right", "B": "reverse"}


class BoardPolicy:
    def __init__(self, bot):
        self.bot = bot
        self.sequence = 0
        self.received = Event()
        self.help_requested = Event()
        self.expected = None
        self.reply = None
        self.tail = b""
        bot.add_rx_listener(self.feed)

    def feed(self, chunk, _now):
        tail = self.tail + chunk
        end = 0
        for match in REPLY.finditer(tail):
            end = match.end()
            message = match[1].decode("ascii")
            if message == "help":
                self.help_requested.set()
            if self.expected is not None and (
                message in ("invalid", "unavailable") or message.split(" ", 1)[0] == self.expected
            ):
                self.reply = message
                self.received.set()
        self.tail = tail[end:][-30:]

    def request(self, command, expected):
        self.reply = None
        self.received.clear()
        self.expected = expected
        try:
            self.bot.send(command.encode("ascii"), echo="X", timeout=0.6, quiet=True)
            if not self.received.wait(0.2):
                raise RuntimeError("No onboard rescue response. Check the Fly Pursuit firmware.")
            if self.reply in ("invalid", "unavailable"):
                raise RuntimeError(f"Onboard rescue policy returned {self.reply}.")
            return self.reply
        finally:
            self.expected = None

    def reset(self):
        self.request("XPNr~", "reset")

    def __call__(self, observation):
        self.sequence = (self.sequence + 1) % 16
        seq = f"{self.sequence:x}"
        ranges = "".join(f"{round(value * 10):02x}" for value in observation["ranges"])
        odor = round(observation["odor"] * 100)
        bearing = observation["target_bearing_deg"]
        bearing = 4095 if bearing is None else round(bearing) + 180
        answer = self.request(f"XPN{seq}{ranges}{odor:02x}{bearing:03x}~", seq)
        return ACTIONS[answer[-1]]
