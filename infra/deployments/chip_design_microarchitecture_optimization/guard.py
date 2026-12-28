"""Single-trial host deadline shared only by the mandatory launcher/profiles."""
import asyncio
import time

class Guard:
    def __init__(self):
        self.started = asyncio.Event()
        self.environment = None
        self.deadline = None

    def begin(self, environment):
        if self.environment is not None:
            raise RuntimeError('Production window cannot restart')
        self.environment = environment
        self.deadline = time.monotonic() + 50400
        self.started.set()

    async def expired(self):
        await self.started.wait()
        await asyncio.sleep(max(0, self.deadline - time.monotonic()))

ACTIVE = None
