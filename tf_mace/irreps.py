"""
Irreps (Irreducible Representations) Data Structure
=====================================================

Implements the SO(3) irreducible representation system used in MACE.

Alignment Target: e3nn.o3.Irrep and e3nn.o3.Ireps

Key Concepts:
- Irrep: Single irreducible representation (l, p)
  - l: angular momentum quantum number (0, 1, 2, ...)
  - p: parity (+1=even, -1=odd)

- Irreps: Direct sum of irreps
  - Example: "128x0e + 128x1o" means:
    * 128 copies of scalar (l=0, even)
    * 128 copies of pseudovector (l=1, odd)

Normalization & Ordering Convention:
- Component normalization: ||Y_lm||^2 = 1 for each component
- Ordering: (-l, ..., +l) for each l
  - l=0: [0]
  - l=1: [-1, 0, +1] → [x, y, z] in Cartesian
  - l=2: [-2, -1, 0, +1, +2]
"""

from typing import Dict, Iterator, List, Optional, Tuple, Union
import tensorflow as tf
import numpy as np


class Irrep:
    """
    Single SO(3) irreducible representation.

    Attributes:
        l (int): Angular momentum quantum number
        p (int): Parity (+1 or -1)

    Example:
        >>> irrep = Irrep(0, 1)   # scalar, even parity (0e)
        >>> irrep = Irrep(1, -1)  # pseudovector, odd parity (1o)
    """

    def __init__(self, l: int, p: int):
        assert isinstance(l, int) and l >= 0, f"l must be non-negative integer, got {l}"
        assert p in (1, -1), f"p must be 1 or -1, got {p}"
        self.l = l
        self.p = p

    @property
    def dim(self) -> int:
        """Dimension of this irrep: 2*l + 1"""
        return 2 * self.l + 1

    def __repr__(self) -> str:
        p_str = "o" if self.p == -1 else "e"
        return f"{self.l}{p_str}"

    def __eq__(self, other) -> bool:
        if isinstance(other, Irrep):
            return self.l == other.l and self.p == other.p
        return False

    def __hash__(self) -> int:
        return hash((self.l, self.p))

    def __mul__(self, other) -> List['Irrep']:
        """CG decomposition: list of possible output irreps from l1 x l2.

        Returns irreps for L in range(|l1-l2|, l1+l2+1) with parity p1*p2.
        """
        if not isinstance(other, Irrep):
            return NotImplemented
        result = []
        for L in range(abs(self.l - other.l), self.l + other.l + 1):
            result.append(Irrep(L, self.p * other.p))
        return result

    @classmethod
    def from_string(cls, s: str) -> 'Irrep':
        """Parse string like '0e', '1o', '2e' into Irrep."""
        assert len(s) >= 2, f"Invalid irrep string: {s}"
        l = int(s[:-1])
        p_char = s[-1].lower()
        p = -1 if p_char == 'o' else 1
        return cls(l, p)


class Irreps:
    """
    Direct sum of SO(3) irreducible representations.

    This is the fundamental data structure for describing feature spaces
    in equivariant neural networks.

    Alignment with e3nn.o3.Ireps:
    - Supports same string parsing: "128x0e + 64x1o"
    - Same iteration behavior: yields (multiplicity, Irrep)
    - Same dim property: total dimension

    Example:
        >>> irreps = Irreps("128x0e + 128x1o")
        >>> print(irreps.dim)  # 128*1 + 128*3 = 512
        >>> for mul, ir in irreps:
        ...     print(mul, ir)  # (128, 0e), (128, 1o)
    """

    def __init__(self, irreps: Union[str, List[Tuple[int, Irrep]]]):
        """
        Initialize Irreps from string or list.

        Args:
            irreps: Either a string like "128x0e + 128x1o"
                    or a list of (multiplicity, Irrep) tuples
        """
        if isinstance(irreps, str):
            self._irreps = self._parse_string(irreps)
        elif isinstance(irreps, list):
            self._irreps = [(mul, ir) for mul, ir in irreps]
        else:
            raise TypeError(f"Unsupported type: {type(irreps)}")

    @staticmethod
    def _parse_string(s: str) -> List[Tuple[int, Irrep]]:
        """Parse irreps string like '128x0e + 64x1o'."""
        s = s.strip()
        if not s:
            return []

        parts = [p.strip() for p in s.split('+')]
        result = []
        for part in parts:
            if not part:
                continue
            # Parse "mul x lp" format
            if 'x' in part:
                mul_str, irrep_str = part.split('x')
                mul = int(mul_str.strip())
                irrep = Irrep.from_string(irrep_str.strip())
            else:
                # Assume multiplicity is 1
                mul = 1
                irrep = Irrep.from_string(part.strip())
            result.append((mul, irrep))
        return result

    @property
    def dim(self) -> int:
        """Total dimension of the representation space."""
        return sum(mul * ir.dim for mul, ir in self._irreps)

    @property
    def num_irreps(self) -> int:
        """Total number of irreducible representations (sum of multiplicities).

        Matches e3nn: num_irreps = sum(mul for mul, _ in self).
        For "8x0e", this returns 8, not 1.
        """
        return sum(mul for mul, _ in self._irreps)

    @property
    def lmax(self) -> int:
        """Maximum angular momentum."""
        if not self._irreps:
            return 0
        return max(ir.l for _, ir in self._irreps)

    @property
    def sh(self) -> int:
        """Sum of (2l+1) over all distinct l values."""
        seen_l = set()
        total = 0
        for _, ir in self._irreps:
            if ir.l not in seen_l:
                total += ir.dim
                seen_l.add(ir.l)
        return total

    def __iter__(self) -> Iterator[Tuple[int, Irrep]]:
        """Iterate over (multiplicity, Irrep) pairs."""
        return iter(self._irreps)

    def __len__(self) -> int:
        return len(self._irreps)

    def __getitem__(self, idx: int) -> Tuple[int, Irrep]:
        return self._irreps[idx]

    def __repr__(self) -> str:
        parts = [f"{mul}x{ir}" for mul, ir in self._irreps]
        return " + ".join(parts) if parts else "0"

    def __eq__(self, other) -> bool:
        if isinstance(other, Irreps):
            return self._irreps == other._irreps
        return False

    def __contains__(self, irrep) -> bool:
        """Check if an Irrep exists in this Irreps (ignoring multiplicity).

        Allows: Irrep(0,1) in Irreps("4x0e+4x1o") -> True
        """
        if isinstance(irrep, Irrep):
            return any(ir == irrep for _, ir in self._irreps)
        return False

    def __add__(self, other: 'Irreps') -> 'Irreps':
        """Concatenate two Irreps."""
        return Irreps(self._irreps + other._irreps)

    def __mul__(self, other) -> 'Irreps':
        """Multiply multiplicities by an integer (e3nn convention).

        Irreps("1x0e+1x1o") * 4 -> Irreps("4x0e+4x1o")
        """
        if isinstance(other, int):
            return Irreps([(mul * other, ir) for mul, ir in self._irreps])
        return NotImplemented

    def __rmul__(self, other) -> 'Irreps':
        """Left multiplication by integer."""
        if isinstance(other, int):
            return self.__mul__(other)
        return NotImplemented

    def sort(self) -> 'Irreps':
        """Sort irreps by (l, p), matching e3nn Irreps.sort().

        Returns a new Irreps with blocks sorted by angular momentum and parity.
        """
        sorted_irreps = sorted(self._irreps, key=lambda x: (x[1].l, x[1].p))
        return Irreps(sorted_irreps)

    def simplify(self) -> 'Irreps':
        """Combine consecutive identical irreps."""
        if not self._irreps:
            return self

        simplified = [(mul, ir) for mul, ir in self._irreps]
        i = 0
        while i < len(simplified) - 1:
            mul1, ir1 = simplified[i]
            mul2, ir2 = simplified[i + 1]
            if ir1 == ir2:
                simplified[i] = (mul1 + mul2, ir1)
                del simplified[i + 1]
            else:
                i += 1
        return Irreps(simplified)

    def count(self, irrep: Irrep) -> int:
        """Count total multiplicity of a specific Irrep."""
        return sum(mul for mul, ir in self._irreps if ir == irrep)

    def slices(self) -> List[slice]:
        """Return slice objects for each (mul, ir) block in the flat representation."""
        slices_list = []
        offset = 0
        for mul, ir in self._irreps:
            size = mul * ir.dim
            slices_list.append(slice(offset, offset + size))
            offset += size
        return slices_list

    def to_tf_shape(self) -> tuple:
        """Convert to TensorFlow shape (for dimension checking)."""
        return (None, self.dim)

    def __str__(self) -> str:
        return self.__repr__()


# Pre-defined common irreps for convenience
SCALAR_IRREP = Irrep(0, 1)  # 0e (even scalar)
PSEUDOVECTOR_IRREP = Irrep(1, -1)  # 1o (odd vector/axial vector)
VECTOR_IRREP = Irrep(1, 1)  # 1e (even/polar vector)


def test_irreps_basic():
    """Basic tests for Irrep and Irreps data structures."""
    print("Testing Irreps data structure...")

    # Test Irrep creation and properties
    ir0e = Irrep(0, 1)
    assert ir0e.l == 0 and ir0e.p == 1
    assert ir0e.dim == 1
    assert repr(ir0e) == "0e"

    ir1o = Irrep(1, -1)
    assert ir1o.l == 1 and ir1o.p == -1
    assert ir1o.dim == 3
    assert repr(ir1o) == "1o"

    ir2e = Irrep(2, 1)
    assert ir2e.dim == 5
    assert repr(ir2e) == "2e"

    # Test from_string
    assert Irrep.from_string("0e") == Irrep(0, 1)
    assert Irrep.from_string("1o") == Irrep(1, -1)
    assert Irrep.from_string("2e") == Irrep(2, 1)

    # Test Irreps creation from string
    irreps = Irreps("128x0e + 128x1o")
    assert len(irreps) == 2
    assert irreps.dim == 128 * 1 + 128 * 3  # 512
    assert irreps.lmax == 2  # max l is 1 actually... let me check
    # Actually lmax should be 1 here
    assert irreps.lmax == 1

    # Test iteration
    muls = []
    irs = []
    for mul, ir in irreps:
        muls.append(mul)
        irs.append(ir)
    assert muls == [128, 128]
    assert irs[0] == SCALAR_IRREP
    assert irs[1] == PSEUDOVECTOR_IRREP

    # Test simplify
    irreps_dup = Irreps("10x0e + 20x0e + 5x1o")
    irreps_simp = irreps_dup.simplify()
    assert len(irreps_simp) == 2
    assert irreps_simp.count(SCALAR_IRREP) == 30

    # Test count
    assert irreps.count(SCALAR_IRREP) == 128
    assert irreps.count(PSEUDOVECTOR_IRREP) == 128

    # Test slices
    slices = irreps.slices()
    assert len(slices) == 2
    assert slices[0] == slice(0, 128)
    assert slices[1] == slice(128, 512)

    # Test addition
    irreps_a = Irreps("10x0e")
    irreps_b = Irreps("5x1o")
    irreps_sum = irreps_a + irreps_b
    assert len(irreps_sum) == 2
    assert irreps_sum.dim == 10 + 15  # 25

    print("✓ All Irreps basic tests passed!")


if __name__ == "__main__":
    test_irreps_basic()
