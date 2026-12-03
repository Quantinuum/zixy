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

"""Zixy.

Zixy is a high performance library for the manipulation of Pauli strings and other quantum
algebraic objects.
"""

# x-release-please-start-version
__version__ = "0.5.0-rc.1"
# x-release-please-end

from zixy import container
from zixy import fermion
from zixy import mappings
from zixy import qubit
from zixy.container.serialization import deserialize, serialize

__all__ = ["container", "fermion", "mappings", "qubit", "serialize", "deserialize"]
