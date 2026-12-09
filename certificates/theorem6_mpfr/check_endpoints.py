"""Use exact rationals to check serialized 45-place endpoints and MPFR hex significands."""
import json,sys
from fractions import Fraction as F
def hex_fraction(s):
    mantissa, power=s.lower().split('p')
    whole, digits=mantissa.split('.')
    return F(int(whole+digits,16), 16**len(digits))*F(2)**int(power)
def mpfr_fraction(s):
    v, power=s.lower().split('@') if '@' in s else (s, '0')
    whole,digits=v.split('.')
    return F(int(whole+digits,16),16**len(digits))*F(16)**int(power)
doc=json.load(open(sys.argv[1]))
assert F(doc['root_OBS_LB'])<=hex_fraction(doc['root_OBS_LB_mpfr_hex'])
assert F(doc['uniform_deviation_probability_UB'])>=hex_fraction(doc['uniform_deviation_probability_UB_mpfr_hex'])
for row in doc['regions']:
    lower,upper,gap=map(F,(row['winner_LB'],row['competitor_UB'],row['gap_LB']))
    assert 0<=hex_fraction(row['winner_LB_mpfr_hex'])-lower<=F(1,10**45)
    assert mpfr_fraction(row['winner_LB_mpfr_base16'])==hex_fraction(row['winner_LB_mpfr_hex'])
    assert mpfr_fraction(row['competitor_UB_mpfr_base16'])==hex_fraction(row['competitor_UB_mpfr_hex'])
    assert 0<=upper-hex_fraction(row['competitor_UB_mpfr_hex'])<=F(1,10**45)
    assert lower-upper>=gap>0 and gap==F(row['gap_over_all_alternatives_LB'])
    assert lower-upper-gap<=F(1,10**45)
print('all four decimal enclosures and serialized gaps verified with exact rationals')
