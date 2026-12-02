import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location('run_playroom4', Path(__file__).resolve().parents[1] / 'scripts/run_playroom4.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class CodeVersionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        for name in ('train.py', 'render.py', 'metrics.py', 'LICENSE.md', 'environment.yml', 'GEOMETRY_ADAPTIVE.md'):
            (self.project / name).write_text('# fixture\n')
        (self.project / '.gitignore').write_text('output/\n')
        for name in ('arguments', 'scene', 'utils', 'gaussian_renderer', 'lpipsPyTorch', 'tests', 'scripts'):
            directory = self.project / name
            directory.mkdir()
            (directory / '__init__.py').write_text('# fixture\n')
        self.git('init', '-q')
        self.git('add', '.')
        self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'Fixture')
        self.root = self.project / 'output/test-run'
        self.root.mkdir(parents=True)
        self.code = self.root / 'code_snapshot'
        patched = patch.multiple(runner, PROJECT=self.project, ROOT=self.root, CODE=self.code, CAP=False)
        patched.start()
        self.addCleanup(patched.stop)

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.project)

    def test_roundtrip_and_cleanup_preserve_results(self):
        (self.root / 'results.json').write_text('{"preserve": true}\n')
        runner.prepare_code()
        record = json.loads((self.root / 'code_git.json').read_text())
        self.assertEqual((self.code / 'train.py').read_bytes(), self.git('show', record['ref'] + ':train.py'))
        runner.release_code()
        self.assertFalse(self.code.exists())
        self.assertTrue(json.loads((self.root / 'code_git.json').read_text())['snapshot_removed'])
        self.assertEqual(json.loads((self.root / 'results.json').read_text()), {'preserve': True})
        runner.prepare_code()
        self.assertTrue(self.code.is_dir())
        runner.release_code()

    def test_uncommitted_source_is_rejected(self):
        (self.project / 'train.py').write_text('# uncommitted\n')
        with self.assertRaisesRegex(RuntimeError, 'Commit source'):
            runner.prepare_code()
        self.assertFalse(self.code.exists())

    def test_cap_dependencies_and_launcher_are_archived(self):
        (self.project / 'CAP_INTEGRATION.txt').write_text('CAP fixture\n')
        dependency = self.project / 'submodules/gsplat-urbangs'
        dependency.mkdir(parents=True)
        (dependency / 'kernel.cu').write_text('// fixture\n')
        self.git('add', '.')
        self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'CAP fixture')
        with patch.object(runner, 'CAP', True):
            runner.prepare_code()
        self.assertTrue((self.code / 'scripts/__init__.py').is_file())
        self.assertEqual((self.code / 'submodules/gsplat-urbangs/kernel.cu').read_text(), '// fixture\n')
        runner.release_code()

    def test_modified_copy_is_not_deleted(self):
        runner.prepare_code()
        (self.code / 'train.py').write_text('# changed\n')
        with self.assertRaisesRegex(RuntimeError, 'source changed'):
            runner.release_code()
        self.assertTrue(self.code.exists())

    def test_extra_file_is_not_deleted(self):
        runner.prepare_code()
        (self.code / 'important.txt').write_text('preserve\n')
        with self.assertRaisesRegex(RuntimeError, 'source changed'):
            runner.release_code()
        self.assertTrue((self.code / 'important.txt').exists())

    def test_changed_tag_is_not_deleted(self):
        runner.prepare_code()
        record = json.loads((self.root / 'code_git.json').read_text())
        (self.project / 'train.py').write_text('# next version\n')
        self.git('add', 'train.py')
        self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'Next')
        self.git('update-ref', record['ref'], 'HEAD')
        with self.assertRaisesRegex(RuntimeError, 'tag changed'):
            runner.release_code()
        self.assertTrue(self.code.exists())

    def test_finished_experiment_is_not_overwritten(self):
        (self.root / 'FINISHED.json').write_text('{}\n')
        with self.assertRaisesRegex(RuntimeError, 'Completed experiment'):
            runner.prepare()
        self.assertFalse(self.code.exists())


if __name__ == '__main__':
    unittest.main()
