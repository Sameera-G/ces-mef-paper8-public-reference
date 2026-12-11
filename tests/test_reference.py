import unittest
from reference.cesmef_reference import Source, compute, js_binary

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.s = [Source("A",1,1,.9,.8,.1,0,.7),
                  Source("B",1,1,.8,.8,.1,0,.3)]

    def test_js_bounds(self):
        self.assertAlmostEqual(js_binary(.5,.5),0,places=10)
        self.assertAlmostEqual(js_binary(0,1),1,places=9)

    def test_missing_source_reduces_coverage(self):
        with_two=compute(self.s)
        with_one=compute([self.s[0], Source("B",0,1,.8,.8,.1,0,.3)])
        self.assertLess(with_one.ec, with_two.ec)
        self.assertEqual(with_one.weights[1],0)

    def test_conflict_decreases_ses_at_constant_ec(self):
        agree=compute([self.s[0], Source("B",1,1,.8,.8,.1,0,.69)])
        disagree=compute(self.s)
        self.assertAlmostEqual(agree.ec,disagree.ec)
        self.assertGreater(disagree.conflict,agree.conflict)
        self.assertLess(disagree.ses,agree.ses)

    def test_all_missing(self):
        no=[Source(s.name,0,s.admissibility,s.quality,s.reliability,
                   s.ood,s.age,s.probability) for s in self.s]
        r=compute(no)
        self.assertAlmostEqual(r.ec,0)
        self.assertAlmostEqual(r.ses,0)
        self.assertEqual(r.prediction,.5)
        self.assertFalse(r.conflict_estimable)

    def test_sufficiency_bounds(self):
        r=compute(self.s)
        self.assertTrue(0 <= r.ses <= r.ec <= 1)

if __name__ == "__main__":unittest.main()
