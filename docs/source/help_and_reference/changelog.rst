.. Issues and PR pairs
.. _Issue-1: https://github.com/aaronriostx/optisteplib/issues/1
.. _PR-2: https://github.com/aaronriostx/optisteplib/pull/2
.. _Issue-3: https://github.com/aaronriostx/optisteplib/issues/3
.. _PR-4: https://github.com/aaronriostx/optisteplib/pull/4
.. _Issue-5: https://github.com/aaronriostx/optisteplib/issues/5
.. _PR-6: https://github.com/aaronriostx/optisteplib/pull/6
.. _Issue-7: https://github.com/aaronriostx/optisteplib/issues/7
.. _PR-8: https://github.com/aaronriostx/optisteplib/pull/8
.. _Issue-9: https://github.com/aaronriostx/optisteplib/issues/9
.. _PR-10: https://github.com/aaronriostx/optisteplib/pull/10
.. _Issue-11: https://github.com/aaronriostx/optisteplib/issues/11
.. _PR-12: https://github.com/aaronriostx/optisteplib/pull/12
.. _Issue-14: https://github.com/aaronriostx/optisteplib/issues/14
.. _PR-16: https://github.com/aaronriostx/optisteplib/pull/16
.. _Issue-17: https://github.com/aaronriostx/optisteplib/issues/17
.. _PR-19: https://github.com/aaronriostx/optisteplib/pull/19
.. _Issue-15: https://github.com/aaronriostx/optisteplib/issues/15
.. _PR-21: https://github.com/aaronriostx/optisteplib/pull/21
.. _Issue-19: https://github.com/aaronriostx/optisteplib/issues/19
.. _PR-22: https://github.com/aaronriostx/optisteplib/pull/22
.. _Issue-24: https://github.com/aaronriostx/optisteplib/issues/24
.. _PR-27: https://github.com/aaronriostx/optisteplib/pull/27
.. _Issue-31: https://github.com/aaronriostx/optisteplib/issues/31
.. _PR-32: https://github.com/aaronriostx/optisteplib/pull/32
.. _Issue-33: https://github.com/aaronriostx/optisteplib/issues/33
.. _PR-34: https://github.com/aaronriostx/optisteplib/pull/34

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
- Renaming the project to OptiStepLib (Issue-15_, PR-21_)
- Updating jacobian and hessian functions to require f0 evaluation to prevent duplicate evaluations (Issue-19_, PR-22_)
- Adding projection method and perturbation flags feature to all optistep modules (Issue-24_, PR-27_)
- Adding feature to report progress data. Still need to find out how to handle function calls properly (Issue-31_, PR-32_)
- Adding feature to optimize with respect to max gradient. Not applicable to Gill-Murray algorithm. (Issue-33_, PR-34_)

Documentation
=============
- Added project logo to sphinx documentation and README. (Issue-3_, PR-4_)
- Added theory and module documentation for Curtis-Reid and Gill-Murray. (Issue-5_, PR-6_)
- Added theory and module documentation for AutoDX. (Issue-7_, PR-8_)
- Added section on error norms. Showed minimum working example with Fike's function using 3 optimal step size selection methods. (Issue-9_, PR-10_)
- Renaming the project to OptiStepLib (Issue-15_, PR-21_)
- Updated numerical examples in documentation with projection method (Issue-24_, PR-27_)
