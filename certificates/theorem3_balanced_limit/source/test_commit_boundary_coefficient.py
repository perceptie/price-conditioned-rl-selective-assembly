"""Signed-kernel and fixed-scale coefficient regressions, not finite-S tests."""
from fractions import Fraction as F
import math
import unittest
from commit_boundary_coefficient import (B,mul,div,exp_negative,point_pdf,
    masses_and_direction,_coefficient_from_masses,coefficient)


class PrimitiveTests(unittest.TestCase):
    def test_signed_interval_products_and_zero_divisor(self):
        x=mul(B(F(-3),F(2)),B(F(-4),F(-1)))
        self.assertLessEqual(x.lower,-8);self.assertGreaterEqual(x.upper,12)
        y=div(B(F(1),F(2)),B(F(-4),F(-2)))
        self.assertLessEqual(y.lower,-1);self.assertGreaterEqual(y.upper,F(-1,4))
        with self.assertRaises(ValueError):div(1,B(F(-1),F(1)))

    def test_range_reduced_exponential_and_density_diagnostic(self):
        for x in (F(0),F(1,2),F(2),F(8)):
            e=exp_negative(x)
            self.assertLessEqual(float(e.lower),math.exp(-float(x)))
            self.assertGreaterEqual(float(e.upper),math.exp(-float(x)))
            p=point_pdf(x)
            diagnostic=math.exp(-float(x*x)/2)/math.sqrt(2*math.pi)
            self.assertLessEqual(float(p.lower),diagnostic)
            self.assertGreaterEqual(float(p.upper),diagnostic)
        with self.assertRaises(ValueError):point_pdf(F(0),F(0))

    def test_invalid_inputs_fail_before_quadrature(self):
        with self.assertRaises(TypeError):coefficient(0.)
        with self.assertRaises(ValueError):coefficient(F(4))
        with self.assertRaises(ValueError):coefficient(F(0),True)
        with self.assertRaises(ValueError):coefficient(F(0),19)

    def test_terminal_variance_improves_at_both_mean_states(self):
        c,lam=F(1,400),F(1,4)
        for r in (10,100,1000):
            v=lambda n:c/(n+lam)
            gain=v(r)+v(r+2)-2*v(r+1)
            self.assertEqual(gain,2*c/((r+lam)*(r+lam+1)*(r+lam+2)))
            self.assertGreater(gain,0)


class CoefficientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mass=masses_and_direction(1000)
        cls.cases=[_coefficient_from_masses(m,1000,cls.mass) for m in (F(0),F(3))]

    def test_all_absorption_windows_and_signed_directions(self):
        u0,u1,u2=self.mass["mass"];d0,d1,d2=self.mass["direction"]
        self.assertLess(u0.upper,u1.lower);self.assertLess(u1.upper,u2.lower)
        self.assertLess(d0.upper,0);self.assertLess(d1.upper,0);self.assertGreater(d2.lower,0)

    def test_opposite_one_read_coefficients_with_full_restart_sensitivities(self):
        near,far=self.cases
        self.assertEqual(near["status"],"POSITIVE_ONE_READ_COEFFICIENT_CERTIFIED")
        self.assertEqual(far["status"],"NEGATIVE_ONE_READ_COEFFICIENT_CERTIFIED")
        self.assertGreater(near["coefficient_enclosure"].lower,0)
        self.assertLess(far["coefficient_enclosure"].upper,0)
        for case in self.cases:
            self.assertTrue(all(g.lower>0 for g in case["sensitivities"]))
            self.assertGreater(case["outer_screen_threshold"].lower,0)
            self.assertIn("negative coefficient does not delete unrestricted observe-first",case["scope"])


if __name__=="__main__":unittest.main()
