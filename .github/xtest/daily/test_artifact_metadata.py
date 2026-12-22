import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from deepep_artifact_metadata import package_properties


class TestArtifactMetadata(unittest.TestCase):
    def setUp(self):
        self.env = {
            'GITHUB_REF_NAME': 'ci/deepep-daily', 'DEEPEP_REVISION': 'a' * 40,
            'BUILD_VERSION': 'comm-20261216222713', 'GITHUB_RUN_ID': '49804446284',
            'GITHUB_RUN_ATTEMPT': '1', 'PCCL_VERSION': 'comm.main-202612161900',
            'SAILSHMEM_VERSION': 'comm.main-202612161901',
        }
        self.wheel = 'deep_ep-2.3.0+local-cp312-cp312-linux_x86_64.whl'

    def test_publishes_source_sdk_and_resolved_versions(self):
        props = package_properties('version: "v2.2.2+eda543" # release\n', self.wheel, self.env)
        self.assertEqual(props['version'], 'comm.ci-deepep-daily-20261216222713-49804446284-1')
        self.assertEqual(props['sdk_version'], '2.2.2')
        self.assertEqual(props['package_version'], '2.3.0+local')
        self.assertEqual(json.loads(props['extra_info']), {
            'comment': 'deepep-ci/deepep-daily-aaaaaaa@sail-2.2.2-eda543'
                       '@pccl-comm.main-202612161900@sailshmem-comm.main-202612161901',
        })
        self.env['GITHUB_RUN_ATTEMPT'] = '2'
        retry = package_properties('version: 2.2.2-eda543\n', self.wheel, self.env)
        self.assertNotEqual(retry['version'], props['version'])

    def test_rejects_wrong_sdk_or_missing_dependency_version(self):
        with self.assertRaisesRegex(ValueError, 'SDK release'):
            package_properties('version: 2.2.1-eda543\n', self.wheel, self.env)
        self.env['PCCL_VERSION'] = ''
        with self.assertRaisesRegex(ValueError, 'runtime version'):
            package_properties('version: 2.2.2-eda543\n', self.wheel, self.env)
