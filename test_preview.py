import unittest
from advantages import compute_veto_gated_advantages as advantages
from generate import build_prompt
from svg_structural_verifier import verify_svg_structure as verify


class Preview(unittest.TestCase):
    def test_anchor_modes(self):
        for kind, mode in [('codeimage', 'static-svg'), ('codevideo', 'animated-svg')]:
            text = build_prompt(kind, 'Lighthouse')
            self.assertIn(mode, text)
            self.assertIn('Spatial Anchor Plan', text)
            self.assertTrue(text.endswith('Lighthouse'))

    def test_veto(self):
        self.assertEqual(advantages([0., 1.], [False, True])[0][1], 0.)

    def test_skip(self):
        for scores, veto in [([1., 1.], [False]*2), ([1., 2.], [True]*2)]:
            self.assertFalse(advantages(scores, veto)[1])

    def test_svg(self):
        svg = '<svg viewBox="0 0 20 20"><rect/><circle/><path/></svg>'
        self.assertTrue(verify(svg)['ok'])
        self.assertIn('codevideo_missing_keyframes', verify(svg, 'codevideo')['errors'])
        self.assertFalse(verify('<!DOCTYPE svg>'+svg)['ok'])

    def test_codec(self):
        import numpy as np
        import world_js_vocoder as v
        x = .3 * np.sin(2*np.pi*220*np.arange(16000)/16000)
        for hop in (320, 640):
            code = v.encode_worldjs_dsl(x, hop=hop)
            a, b = v.decode_worldjs_python(code), v.decode_worldjs_node(code)
            self.assertEqual(a.shape, x.shape)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)
