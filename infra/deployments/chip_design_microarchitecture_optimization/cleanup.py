"""Bounded cleanup reused from research r03 (no Harbor or provider imports)."""
import asyncio
import json

async def cancellation_safe(awaitable, on_cancel=None):
    task = asyncio.create_task(awaitable)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    result = task.result()
    if cancelled:
        if on_cancel is not None:
            await cancellation_safe(on_cancel())
        raise asyncio.CancelledError
    return result

async def stop_owned(environment):
    await asyncio.wait_for(environment.stop(delete=True), 120)

async def drain(environment):
    result = await asyncio.wait_for(environment.exec(
        command='/usr/bin/python3 -I /opt/task_infra/loop_test.py drain',
        user='root', timeout_sec=40), 40)
    if result.return_code != 0 or json.loads(result.stdout).get('ok') is not True:
        raise RuntimeError('Feedback drain failed')

async def finish(environment, known_terminal, admit):
    try:
        if not known_terminal:
            raise RuntimeError('Agent terminal state unconfirmed')
        await drain(environment)
        await admit()
    except BaseException:
        await cancellation_safe(stop_owned(environment))
        raise
