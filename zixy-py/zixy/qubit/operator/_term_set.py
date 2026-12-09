# Copyright 2026 Quantinuum
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Term sets for qubit operators."""

from __future__ import annotations

from sympy import Expr

from zixy._zixy import PauliMatrix, QubitPauliArray
from zixy.container.coeff import ComplexSign, Sign
from zixy.qubit._term_set import TermSet as TermSetBase
from zixy.qubit.operator._string import StringSpec
from zixy.qubit.operator._terms import (
    ComplexSignTerms,
    ComplexTerms,
    RealTerms,
    SignTerms,
    SymbolicTerms,
    Terms,  # noqa: TC001 (runtime type hints)
)
from zixy.utils import classfactory


class TermSet[C: (float, complex, Sign, ComplexSign, Expr)](
    TermSetBase[QubitPauliArray, StringSpec, C, PauliMatrix]
):
    """A collection of unique terms consisting of Pauli strings and coefficients.

    A set-like container of qubit-based terms that may be used to store unique terms and perform
    set-like operations on them.

    Note:
        Coefficients are mutable in-place, but strings are the keys of a hashmap and therefore
        are not.
    """

    terms_type: classfactory[Terms[C]] = classfactory()


class SignTermSet(TermSet[Sign]):
    """A collection of unique terms consisting of Pauli strings and sign coefficients.

    A set-like container of qubit-based terms with :class:`~zixy.container.coeff.Sign`
    coefficients that may be used to store unique terms and perform set-like operations on them.

    Note:
        Coefficients are mutable in-place, but strings are the keys of a hashmap and therefore
        are not.
    """

    terms_type: type[SignTerms] = SignTerms


class ComplexSignTermSet(TermSet[ComplexSign]):
    """A collection of unique terms consisting of Pauli strings and complex sign coefficients.

    A set-like container of qubit-based terms with
    :class:`~zixy.container.coeff.ComplexSign` coefficients that may be used to store unique
    terms and perform set-like operations on them.

    Note:
        Coefficients are mutable in-place, but strings are the keys of a hashmap and therefore
        are not.
    """

    terms_type: type[ComplexSignTerms] = ComplexSignTerms


class RealTermSet(TermSet[float]):
    """A collection of unique terms consisting of Pauli strings and real coefficients.

    A set-like container of qubit-based terms with ``float`` coefficients that may be used to
    store unique terms and perform set-like operations on them.

    Note:
        Coefficients are mutable in-place, but strings are the keys of a hashmap and therefore
        are not.
    """

    terms_type: type[RealTerms] = RealTerms


class ComplexTermSet(TermSet[complex]):
    """A collection of unique terms consisting of Pauli strings and complex coefficients.

    A set-like container of qubit-based terms with ``complex`` coefficients that may be used to
    store unique terms and perform set-like operations on them.

    Note:
        Coefficients are mutable in-place, but strings are the keys of a hashmap and therefore
        are not.
    """

    terms_type: type[ComplexTerms] = ComplexTerms


class SymbolicTermSet(TermSet[Expr]):
    """A collection of unique terms consisting of Pauli strings and symbolic coefficients.

    A set-like container of qubit-based terms that may be used to store unique terms and perform
    set-like operations on them.

    Note:
        Coefficients are mutable in-place, but strings are the keys of a hashmap and therefore
        are not.
    """

    terms_type: type[SymbolicTerms] = SymbolicTerms
