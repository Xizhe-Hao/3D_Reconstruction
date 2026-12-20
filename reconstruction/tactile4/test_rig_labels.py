"""The scalar sink and the machine travel have different reference sources."""

import unittest
from pathlib import Path


class ReplayLabels(unittest.TestCase):
    def test_depth_sink_reference(self):
        html = Path(__file__).with_name("rig_view.html").read_text()
        script = Path(__file__).with_name("rig.js").read_text()
        self.assertIn("下沉参考值取自 D405", html)
        self.assertIn("['下沉 / mm',s,data.sink[i]]", script)
        self.assertNotIn("压入量参考来自试验机行程", html)
