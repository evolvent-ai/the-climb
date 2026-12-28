"""Run Harbor's standard verifier against the exact grader baked into the image."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex

from harbor.verifier.verifier import Verifier

PRIVATE = '/opt/task_grader/private'
FILES = ('final-evaluation.json', 'final-evaluation.source.tar.gz')


class BakedVerifier(Verifier):
    async def verify(self):
        # Harbor expects /tests/test.sh. The alias changes no evaluator bytes and
        # prevents a local source upload from replacing the published grader.
        prepare = await self.environment.exec(
            command="test -f /opt/task_grader/test.sh && "
                    "if test -d /tests && ! test -L /tests; then rmdir /tests; fi && "
                    "if ! test -e /tests; then ln -s /opt/task_grader /tests; fi && "
                    "test \"$(readlink -f /tests)\" = /opt/task_grader",
            user='root',
        )
        if prepare.return_code != 0:
            raise RuntimeError('Cannot expose the immutable grader at Harbor /tests')
        self._skip_tests_upload = True
        result = await super().verify()
        code = "import hashlib,json;from pathlib import Path;root=Path(" + repr(PRIVATE) + ");" \
               "print(json.dumps({name:hashlib.sha256((root/name).read_bytes()).hexdigest() " \
               "for name in " + repr(FILES) + "}))"
        inventory = await self.environment.exec(
            command='/usr/local/bin/python3 -I -c ' + shlex.quote(code), user='root')
        if inventory.return_code != 0:
            raise RuntimeError('Baked verifier did not produce protected evidence')
        expected = json.loads(inventory.stdout)
        if set(expected) != set(FILES):
            raise ValueError('Unexpected protected evidence inventory')
        destination = self.trial_paths.artifacts_dir / 'protected-audit'
        destination.mkdir(exist_ok=False)
        for name in FILES:
            path = destination / name
            await self.environment.download_file(PRIVATE + '/' + name, path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]:
                raise ValueError('Protected evidence transfer changed its bytes')
        (destination / 'collection.json').write_text(json.dumps({
            'complete': True, 'grader_source': '/opt/task_grader',
            'tests_upload': False, 'files': expected,
            'image': self.task.config.environment.docker_image,
            'cpu_allocation': self.environment._cpu_config(),
            'memory_allocation': self.environment._memory_config(),
            'collector_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }, indent=2) + '\n')
        return result
