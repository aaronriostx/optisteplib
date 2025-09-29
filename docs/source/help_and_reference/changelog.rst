.. Issues and PR pairs
.. _Issue-1: https://github.com/aaronriostx/steppylib/issues/1
.. _PR-2: https://github.com/aaronriostx/steppylib/pull/2
.. _Issue-3: https://github.com/aaronriostx/steppylib/issues/3
.. _PR-4: https://github.com/aaronriostx/steppylib/pull/4
.. _Issue-5: https://github.com/aaronriostx/steppylib/issues/5
.. _PR-6: https://github.com/aaronriostx/steppylib/pull/6
.. _Issue-7: https://github.com/aaronriostx/steppylib/issues/7
.. _PR-8: https://github.com/aaronriostx/steppylib/pull/8
.. _Issue-9: https://github.com/aaronriostx/steppylib/issues/9
.. _PR-10: https://github.com/aaronriostx/steppylib/pull/10
.. _Issue-11: https://github.com/aaronriostx/steppylib/issues/11
.. _PR-12: https://github.com/aaronriostx/steppylib/pull/12
.. _Issue-14: https://github.com/aaronriostx/steppylib/issues/14
.. _PR-16: https://github.com/aaronriostx/steppylib/pull/16
.. _Issue-17: https://github.com/aaronriostx/steppylib/issues/17
.. _PR-18: https://github.com/aaronriostx/steppylib/pull/18

#########
Changelog
#########

*************
Version 0.1.0
*************

Bug Fixes
=========

Internal Changes
================
- Added initial repository structure with minimal html documentation hosting. (Issue-1_, PR-2_)
- Added Gill-Murray algorithm and is consistent with Curtis-Reid returns. (Issue-5_, PR-6_)
- Added AutoDX algorithm without external dependencies. Limited to first-order derivatives (Issue-7_, PR-8_)
- Updated functions to handle scalar and multivalued functions. Also added generalized way to track function calls (Issue-11_, PR-12_)
- Updated Curtis-Reid, Gill-Murray and AutoDX to handle scalar, multivalued and multivariate functions (Issue-14_, PR-16_)
- Added example showing how optimal step size selection algorithms are used for a finite element simulation (Issue-17_, PR-19_)

Documentation
=============
- Added project logo to sphinx documentation and README. (Issue-3_, PR-4_)
- Added theory and module documentation for Curtis-Reid and Gill-Murray. (Issue-5_, PR-6_)
- Added theory and module documentation for AutoDX. (Issue-7_, PR-8_)
- Added section on error norms. Showed minimum working example with Fike's function using 3 optimal step size selection methods. (Issue-9_, PR-10_)