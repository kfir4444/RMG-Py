#!/usr/bin/env python3

###############################################################################
#                                                                             #
# RMG - Reaction Mechanism Generator                                          #
#                                                                             #
# Copyright (c) 2002-2023 Prof. William H. Green (whgreen@mit.edu),           #
# Prof. Richard H. West (r.west@neu.edu) and the RMG Team (rmg_dev@mit.edu)   #
#                                                                             #
# Permission is hereby granted, free of charge, to any person obtaining a     #
# copy of this software and associated documentation files (the 'Software'),  #
# to deal in the Software without restriction, including without limitation   #
# the rights to use, copy, modify, merge, publish, distribute, sublicense,    #
# and/or sell copies of the Software, and to permit persons to whom the       #
# Software is furnished to do so, subject to the following conditions:        #
#                                                                             #
# The above copyright notice and this permission notice shall be included in  #
# all copies or substantial portions of the Software.                         #
#                                                                             #
# THE SOFTWARE IS PROVIDED 'AS IS', WITHOUT WARRANTY OF ANY KIND, EXPRESS OR  #
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,    #
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE #
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER      #
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING     #
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER         #
# DEALINGS IN THE SOFTWARE.                                                   #
#                                                                             #
###############################################################################

"""
This module contains unit tests of the :mod:`arkane.kinetics` module.
"""


import logging

import numpy as np

from rmgpy.reaction import Reaction
from rmgpy.species import Species, TransitionState
from rmgpy.statmech import Conformer, HarmonicOscillator, HinderedRotor, IdealGasTranslation, NonlinearRotor

from arkane import input as arkane_input
from arkane.kinetics import KineticsJob, symmetry_path_count


class ArkaneKineticsTest:
    """
    Contains unit tests for the Arkane Kinetics module
    """

    def test_give_tlist_for_kineticsjob(self):
        """
        Ensures that the proper temperature ranges are set when Tlist is specified
        """
        rxn = Reaction(transition_state=TransitionState())
        t_list = [50.7, 100, 300, 800, 1255]
        kjob = KineticsJob(rxn, Tlist=(t_list, "K"))
        assert min(t_list) == kjob.Tmin.value_si
        assert max(t_list) == kjob.Tmax.value_si
        assert len(t_list) == kjob.Tcount

    def test_give_temperature_range_for_kineticsjob(self):
        """
        Ensures that Tlist is set when a range of temperatures is specified
        """
        rxn = Reaction(transition_state=TransitionState())
        kjob = KineticsJob(rxn, Tmin=(50, "K"), Tmax=(4000, "K"), Tcount=5)
        assert 5 == len(kjob.Tlist.value_si)
        assert 50 == min(kjob.Tlist.value_si)
        assert round(abs(4000 - max(kjob.Tlist.value_si)), 7) == 0
        inverse_tlist = 1 / kjob.Tlist.value_si
        assert (
            round(abs(inverse_tlist[1] - inverse_tlist[0]) - abs(inverse_tlist[-1] - inverse_tlist[-2]), 7) == 0
        ), f"The points for fitting do not appear 1/T spaced. Obtained values of {inverse_tlist[1] - inverse_tlist[0]} and {inverse_tlist[-1] - inverse_tlist[-2]}"

    def test_get_tlist_for_kineticsjob(self):
        """
        Ensures that Tlist is set when no range is specified
        """
        rxn = Reaction(transition_state=TransitionState())
        kjob = KineticsJob(rxn)
        assert round(abs(298 - kjob.Tmin.value_si), 7) == 0
        assert round(abs(2500 - kjob.Tmax.value_si), 7) == 0
        assert 50 == kjob.Tcount
        assert 50 == len(kjob.Tlist.value_si)
        assert round(abs(298 - min(kjob.Tlist.value_si)), 7) == 0
        assert round(abs(2500 - max(kjob.Tlist.value_si)), 7) == 0
        inverse_tlist = 1 / kjob.Tlist.value_si
        assert (
            round(abs(inverse_tlist[1] - inverse_tlist[0]) - abs(inverse_tlist[-1] - inverse_tlist[-2]), 7) == 0
        ), f"The points for fitting do not appear 1/T spaced. Obtained values of {inverse_tlist[1] - inverse_tlist[0]} and {inverse_tlist[-1] - inverse_tlist[-2]}"


def conformer(e0, rotor_symmetries, optical_isomers, external_symmetry=1):
    """A conformer of a radical with hindered rotors of the given symmetry numbers."""
    modes = [IdealGasTranslation(mass=(58.0, 'amu')),
             NonlinearRotor(inertia=([30.0, 110.0, 120.0], 'amu*angstrom^2'), symmetry=external_symmetry),
             HarmonicOscillator(frequencies=([400.0, 800.0, 1200.0, 1500.0, 3000.0], 'cm^-1'))]
    modes += [HinderedRotor(inertia=(3.0, 'amu*angstrom^2'), symmetry=sym, barrier=(12.0, 'kJ/mol'))
              for sym in rotor_symmetries]
    return Conformer(E0=(e0, 'kJ/mol'), modes=modes, spin_multiplicity=2, optical_isomers=optical_isomers)


def hydrogen_shift(reactant_rotors, reactant_isomers, ts_rotors, ts_isomers, label='rxn'):
    """A unimolecular reaction whose structures carry the symmetry numbers of the campaign's hydrogen shifts."""
    reactant = Species(label='R', conformer=conformer(0.0, reactant_rotors, reactant_isomers))
    product = Species(label='P', conformer=conformer(-20.0, reactant_rotors, reactant_isomers))
    ts = TransitionState(label='TS', conformer=conformer(150.0, ts_rotors, ts_isomers),
                         frequency=(-1500.0, 'cm^-1'))
    return Reaction(label=label, reactants=[reactant], products=[product], transition_state=ts)


class TestLabeledPaths:
    """
    The reconciliation of a given number of labeled reaction paths with the paths that the symmetry numbers count,
    on the symmetry numbers of four hydrogen shifts: sec-butyl 1,3 (reactant rotors 3, 1, 3; saddle point rotor 3,
    two optical isomers; three maps, each through both faces of the radical center), 3-pentyl 1,3 (reactant rotors 3,
    1, 3, 1 in a conformer with no twofold axis; saddle point rotors 1, 3, two optical isomers; six maps), and one
    face of 2-methylbutyl 1,3 (chiral reactant with rotors 2, 3, 1, 3; saddle point rotors 3, 3; one map).
    """

    def test_symmetry_path_count(self):
        """The count is sigma / m of the reactants over sigma / m of the transition state."""
        assert symmetry_path_count(hydrogen_shift([3, 1, 3], 1, [3], 2)) == 6
        assert symmetry_path_count(hydrogen_shift([3, 1, 3, 1], 1, [1, 3], 2)) == 6
        assert symmetry_path_count(hydrogen_shift([2, 3, 1, 3], 2, [3, 3], 2)) == 2
        rxn = hydrogen_shift([3, 1, 3, 1], 1, [1, 3], 2)
        rxn.reactants[0].conformer.modes[1].symmetry = 2  # a conformer with a twofold axis
        assert symmetry_path_count(rxn) == 12

    def test_the_second_end_of_3_pentyl_is_added(self):
        """Twelve labeled paths (six maps, two faces) against six counted multiply the rate by two."""
        job = KineticsJob(hydrogen_shift([3, 1, 3, 1], 1, [1, 3], 2), labeled_paths=12)
        assert job.reconcile_labeled_paths() == 2
        assert job.symmetry_path_count == 6

    def test_paths_the_symmetry_numbers_count_change_nothing(self):
        """sec-butyl and a face of 2-methylbutyl, whose symmetry numbers count every path, keep their rates."""
        assert KineticsJob(hydrogen_shift([3, 1, 3], 1, [3], 2), labeled_paths=6).reconcile_labeled_paths() == 1
        assert KineticsJob(hydrogen_shift([2, 3, 1, 3], 2, [3, 3], 2), labeled_paths=2).reconcile_labeled_paths() == 1

    def test_a_fractional_quotient_warns_and_leaves_the_rate(self, caplog):
        """Three maps of sec-butyl given without their faces are half the six counted paths: no factor, a warning."""
        job = KineticsJob(hydrogen_shift([3, 1, 3], 1, [3], 2), labeled_paths=3)
        with caplog.at_level(logging.WARNING):
            assert job.reconcile_labeled_paths() == 1
        assert 'not a whole multiple' in caplog.text

    def test_the_rate_carries_the_factor(self):
        """The fitted rate of 3-pentyl with twelve labeled paths is twice the rate without a count."""
        tlist = ([400.0, 500.0, 700.0, 1000.0, 1500.0, 2000.0], 'K')
        plain = KineticsJob(hydrogen_shift([3, 1, 3, 1], 1, [1, 3], 2), Tlist=tlist, three_params=True)
        plain.generate_kinetics()
        counted = KineticsJob(hydrogen_shift([3, 1, 3, 1], 1, [1, 3], 2), Tlist=tlist, three_params=True,
                              labeled_paths=12)
        counted.generate_kinetics()
        for t in (500.0, 1000.0, 1500.0):
            ratio = (counted.reaction.kinetics.get_rate_coefficient(t)
                     / plain.reaction.kinetics.get_rate_coefficient(t))
            assert np.isclose(ratio, 2.0, rtol=1e-3)
        no_count = KineticsJob(hydrogen_shift([3, 1, 3, 1], 1, [1, 3], 2), Tlist=tlist)
        no_count.generate_kinetics()
        assert no_count.path_factor == 1 and no_count.symmetry_path_count is None

    def test_the_input_passes_the_count_to_the_kinetics_job(self):
        """reaction(labeledPaths=...) reaches the kinetics() job of that reaction, and a bad count is refused."""
        rxn = hydrogen_shift([3, 1, 3, 1], 1, [1, 3], 2)
        saved = (dict(arkane_input.species_dict), dict(arkane_input.transition_state_dict),
                 dict(arkane_input.reaction_dict), dict(arkane_input.labeled_paths_dict), list(arkane_input.job_list))
        try:
            arkane_input.species_dict.update({'R_test': rxn.reactants[0], 'P_test': rxn.products[0]})
            arkane_input.transition_state_dict['TS_test'] = rxn.transition_state
            arkane_input.reaction('pentyl_test', ['R_test'], ['P_test'], transitionState='TS_test', labeledPaths=12)
            arkane_input.kinetics('pentyl_test')
            assert arkane_input.job_list[-1].labeled_paths == 12
            arkane_input.reaction('plain_test', ['R_test'], ['P_test'], transitionState='TS_test')
            arkane_input.kinetics('plain_test')
            assert arkane_input.job_list[-1].labeled_paths is None
            for bad in (0, 2.5, True):
                try:
                    arkane_input.reaction('bad_test', ['R_test'], ['P_test'], transitionState='TS_test',
                                          labeledPaths=bad)
                except Exception as e:
                    assert 'labeledPaths' in str(e)
                else:
                    raise AssertionError(f'labeledPaths={bad!r} was accepted')
        finally:
            for current, old in zip((arkane_input.species_dict, arkane_input.transition_state_dict,
                                     arkane_input.reaction_dict, arkane_input.labeled_paths_dict), saved[:4]):
                current.clear()
                current.update(old)
            arkane_input.job_list[:] = saved[4]
