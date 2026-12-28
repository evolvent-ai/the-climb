"""Convex semilocal meta-GGA mixture with analytic local potentials.

The uniform-density limits and spin symmetries of the constituent forms are
preserved. The Minnesota components share one polynomial form and have been
combined algebraically before evaluation. No nonlocal correlation is used.
"""
from xc_mixture import evaluate_mixture
from spin_correction import correction
from local_xc import evaluate_local
from local_gates import mix_local
from xc_mixture import _weighted_sum

_MN_X = (0.672231131, -1.5463009515000001, -1.818059523, 2.8415349930000002, 2.31497734, 0.5701910754999999, 0.908368589, -9.8546859955, -11.0500572475, -5.706926188000001, 0.14457176900000013, 5.281270409, -4.281432969999999, -9.3707393445, 5.710739474, -15.715350325, -6.898170511, 12.96108849, 1.3483094544999998, 6.9532326455, 2.637620807, -10.336560259, -6.4154577175, -5.630395072500001, 9.552446098, 11.572840466499999, 0.21301066599999996, 5.128889057, -0.791789131, -11.482143081, -1.7977120215, -6.1388943455, 1.0075308815, 10.272872487, 8.3523329355, 18.466748420000002, 17.4264641515, 0.6345997725, -0.3975053055, -1.757418539)
_MN_C = (0.9182595435, -0.48859113200000004, 5.689384047, -3.7897413909999997, -3.035611705, -2.3069175175, 6.7987000435, 1.4794883585, 4.3051913, 0.0, 0.0, 0.0, 0.675949866, -6.7606339564999995, 1.588529685, 2.6391957895, 12.982802635, -3.9421953315, 0.21076923250000057, 1.62937538, -6.9842895815, 0.0, 0.0, 0.0)


_COMPONENTS = ((254, 0.20, ()), (260, 0.60, _MN_X),
               (261, 0.60, _MN_C), (293, 0.20, ()), (294, 0.20, ()))

_SPIN_COEFFICIENTS = (0.0053299586978562885, 0.007709998018260038,
                      0.007460571052672696, 0.0004011702188614458,
                      0.0006003041531772014, 0.0005349319612762,
                      0.008316919540983523, 0.010641643502250612,
                      0.007611948531924185, 0.003204955944742224)


def exchange_correlation(rho, sigma, tau, *, spin_polarized, xp):
    result, values = evaluate_mixture(_COMPONENTS, rho, sigma, tau,
                              spin_polarized=spin_polarized, xp=xp, return_components=True)
    b97x = evaluate_local(254, rho, sigma, tau,
                          parameters=(1.,1.308,1.901,.416,3.07)+(0.,)*10,
                          spin_polarized=spin_polarized, xp=xp)
    add_x = _weighted_sum((.2,.6,.2), xp)
    base_x = tuple(add_x(b97x[i],values[1][i],values[3][i]) for i in range(4))
    target = evaluate_local(260, rho, sigma, tau,
                            spin_polarized=spin_polarized, xp=xp)
    delta = tuple(a-b for a,b in zip(target,base_x))
    zero = tuple(xp.zeros_like(a) for a in delta)
    shift = mix_local(zero, delta, rho, sigma, tau, kind="valence", coefficient=.20,
                      spin_polarized=spin_polarized, xp=xp)
    result = tuple(a+b for a,b in zip(result,shift))
    term = correction(rho, sigma, tau, coefficients=_SPIN_COEFFICIENTS,
                      spin_polarized=spin_polarized, xp=xp)
    return tuple(a + b for a, b in zip(result, term))


def get_d4_parameters():
    return {'s6': 1.0, 's8': 0.55, 's9': 1.0,
            'a1': 0.4288, 'a2': 6.0, 'alp': 16.0}
