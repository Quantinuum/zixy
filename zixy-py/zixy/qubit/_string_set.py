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

"""String sets for qubit systems."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

from zixy._zixy import Qubits
from zixy.container.string_set import StringSet as BaseStringSet
from zixy.qubit._strings import Strings  # noqa: TC001 (runtime type hints)
from zixy.utils import classfactory

if TYPE_CHECKING:
    from collections.abc import Iterable

    from zixy._zixy import QubitArray
    from zixy.container.string import String as BaseString


class StringSet[ImplT: QubitArray[Any, Any], SpecT, ElemT](BaseStringSet[ImplT, SpecT]):
    """A collection of unique strings.

    A set-like container of qubit-based strings that may be used to store unique strings and
    perform set-like operations on them.
    """

    strings_type: classfactory[Strings[ImplT, SpecT, ElemT]] = classfactory()

    def __init__(self, qubits: int | Qubits = 0):
        """Initialize the string set.

        Args:
            qubits: The qubit register or qubit count.
        """
        super().__init__(
            self.strings_type.string_type.impl_type(
                qubits if isinstance(qubits, Qubits) else Qubits.from_count(qubits)
            )
        )

    @classmethod
    def from_iterable(
        cls, source: Iterable[SpecT | BaseString[ImplT, SpecT]], qubits: int | Qubits = 0
    ) -> Self:
        """Create an owning collection from an iterable of strings.

        Args:
            source: Iterable of compatible strings or string specifiers.
            qubits: The qubit register or qubit count.

        Returns:
            An independent owning instance of ``cls``.
            Duplicate strings appear only once.
        """
        return super().from_iterable(source, qubits)
