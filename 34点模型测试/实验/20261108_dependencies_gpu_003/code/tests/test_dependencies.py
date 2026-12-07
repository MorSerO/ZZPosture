from __future__ import annotations

from importlib import metadata
import unittest
from unittest.mock import patch

from metrabs_bench.dependencies import CORE, inspect_dependencies


class DependencyTests(unittest.TestCase):
    def test_empty_environment_reports_all_core_packages_together(self):
        with patch('metrabs_bench.dependencies.metadata.version', side_effect=metadata.PackageNotFoundError), \
             patch('metrabs_bench.dependencies.util.find_spec', return_value=None):
            result = inspect_dependencies(gpu=True)
        self.assertEqual({row['package'] for row in result['issues']}, {row[0] for row in CORE})
        self.assertEqual(result['cuda_dependency_check'], 'pending_tensorflow_installation')
        self.assertFalse(result['tensorflow_imported'])

    def test_installed_but_unimportable_package_is_not_accepted(self):
        versions = {name: version for name, _, version in CORE}
        with patch('metrabs_bench.dependencies.metadata.version', side_effect=versions.__getitem__), \
             patch('metrabs_bench.dependencies.util.find_spec', side_effect=lambda name: None if name == 'PIL' else object()):
            result = inspect_dependencies()
        self.assertEqual([row['package'] for row in result['issues']], ['Pillow'])

    def test_cuda_extra_markers_and_versions_are_checked(self):
        versions = {name: version for name, _, version in CORE}
        versions['nvidia-test-cu12'] = '1.0'
        def version(name):
            if name not in versions:
                raise metadata.PackageNotFoundError(name)
            return versions[name]
        requires = ['nvidia-test-cu12>=2; extra == "and-cuda"',
                    'nvidia-missing-cu12>=1; extra == "and-cuda"',
                    'nvidia-ignored-cu12>=1; extra == "other"']
        with patch('metrabs_bench.dependencies.metadata.version', side_effect=version), \
             patch('metrabs_bench.dependencies.metadata.requires', return_value=requires), \
             patch('metrabs_bench.dependencies.util.find_spec', return_value=object()):
            result = inspect_dependencies(gpu=True)
        self.assertEqual({r['package']: r['state'] for r in result['issues']},
                         {'nvidia-test-cu12': 'version_mismatch', 'nvidia-missing-cu12': 'missing'})


if __name__ == '__main__':
    unittest.main()
