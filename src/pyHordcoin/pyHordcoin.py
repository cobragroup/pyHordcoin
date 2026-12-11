# Copyright (c) 2026 Giulio Tani Raffaelli (Institute of Computer Science, Czech Academy of Sciences)
# Copyright (c) 2026 Jakub Kislinger
# Copyright (c) 2026 Jaroslav Hlinka (Institute of Computer Science, Czech Academy of Sciences)
# Copyright (c) 2026 Tomáš Kroupa (Czech Technical University)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from juliacall import Main as jl, convert, JuliaError, AnyValue
import numpy as np
import os, sys
import platformdirs, shutil
from importlib.resources import as_file, files
from typing import cast, Dict, Tuple

_ENV_VERSION = "1"
def _init_julia_env():
    env = platformdirs.user_cache_path("pyHordcoin") / "julia" / _ENV_VERSION
    if not os.path.isdir(env):
        env.mkdir(parents=True)
        source = files("pyHordcoin").joinpath("julia")
        for filename in ("Project.toml", "Manifest.toml"):
            if not (env / filename).exists():
                with as_file(source / filename) as f:
                    shutil.copy2(f, env)

    jl.seval("using Pkg")
    jl.seval(f'Pkg.activate(raw"{env}")')
    jl.seval("Pkg.instantiate()")
    jl.seval("using Hordcoin")
    print("Julia environment initialized.")
    sys.stderr.flush()
    sys.stdout.flush()


_init_julia_env()


def julia_version():
    return str(jl.seval("Base.pkgversion(Hordcoin)"))

AVAILABLE_OPTIMIZERS = ("SCS", "Mosek")


class AbstractOptimizer:
    """Abstract class for all the optimizers."""

    Optimizer = None
    initd = False
    init_string = ""

    def __init__(self) -> None:
        self.load_lib()

    @classmethod
    def load_lib(cls):
        """
        Load the Julia library.

        This function is called automatically when the object is created.
        It takes the init_string from the class and executes it in the Julia environment.
        After it has been called, the initd flag of the class is set to True.
        """
        if not cls.initd:
            try:
                jl.seval(f"using {cls.init_string}")
            except JuliaError:
                jl.seval(f"""
                    import Pkg
                    Pkg.add("{cls.init_string}")
                    using {cls.init_string}
                    """)
            cls.initd = True


class SCS(AbstractOptimizer):
    init_string = "SCS"

    def __init__(self) -> None:
        """
        Initialises the SCS optimizer.

        Calls the parent class's __init__ to load the Julia library, and then sets the Optimizer attribute to the SCS optimizer.
        """

        super().__init__()
        self.Optimizer = jl.SCS.Optimizer()

    def __repr__(self):
        return "SCS()"


class Mosek(AbstractOptimizer):
    init_string = "MosekTools"

    def __init__(self) -> None:
        """
        Initialises the Mosek optimizer.

        Calls the parent class's __init__ to load the Julia library, and then sets the Optimizer attribute to the Mosek optimizer.
        """

        super().__init__()
        self.Optimizer = jl.MosekTools.Optimizer()

    def __repr__(self):
        return "Mosek()"


class OptimizationMethod:
    method = None


class EntropyMethod(OptimizationMethod):
    pass


class RawPolymatroid(EntropyMethod):

    def __init__(
        self,
        zhang_yeung: bool = False,
        tolerance: tuple[float, float] | float = (1e-4, 1e-4),
        optimizer: AbstractOptimizer = SCS(),
        mle_correction: bool = False,
    ):
        """
        Initialises the RawPolymatroid optimization method for fixed marginal entropy optimization.

        Parameters
        ----------
        zhang_yeung : bool, optional
            Whether to include Zhang-Yeung inequalities (default False).
        optimizer : AbstractOptimizer, optional
            Optimizer to use (default SCS).
        mle_correction : bool, optional
            Apply MLE bias correction (default False).
        """

        super().__init__()
        self.zhang_yeung = zhang_yeung
        if isinstance(tolerance, float):
            self.tolerance = (tolerance, tolerance)
        else:
            self.tolerance = tolerance
        self.optimizer = optimizer
        self.mle_correction = mle_correction
        self.method = jl.RawPolymatroid(
            mle_correction,
            zhang_yeung,
            convert(jl.Tuple, self.tolerance),
            optimizer.Optimizer,
        )

    def __repr__(self):
        return f"RawPolymatroid(zhang_yeung={self.zhang_yeung}, tolerance=({self.tolerance[0]},{self.tolerance[1]}), optimizer={self.optimizer}, mle_correction={self.mle_correction})"


class GCache:
    def __init__(self, init=2, max_len=50000):
        self.init = init
        self.max_len = max_len
        self.cache = jl.GCache(init_len=init, max_len=max_len)

    def __repr__(self):
        return f"GCache(init={self.init}, max_len={self.max_len})"


class GPolymatroid(EntropyMethod):

    def __init__(
        self,
        zhang_yeung: bool = False,
        optimizer: AbstractOptimizer = SCS(),
        tolerance: tuple[float, float] | float = (1e-4, 1e-4),
        cache: GCache = GCache(),
    ):
        """
        Initialises the Grassberger-corrected Polymatroid optimization method for fixed marginal entropy optimization.

        Parameters
        ----------
        zhang_yeung : bool, optional
            Whether to include Zhang-Yeung inequalities (default False).
        optimizer : AbstractOptimizer, optional
            Optimizer to use (default SCS).
        tolerance : float, optional
            Relative tolerance for constraints (default 0).
        """

        super().__init__()
        self.zhang_yeung = zhang_yeung
        self.optimizer = optimizer
        if isinstance(tolerance, float):
            self.tolerance = (tolerance, tolerance)
        else:
            self.tolerance = tolerance
        self.cache = cache
        self.method = jl.GPolymatroid(
            zhang_yeung,
            optimizer.Optimizer,
            convert(jl.Tuple, self.tolerance),
            cache.cache,
        )

    def __repr__(self):
        return f"GPolymatroid(zhang_yeung={self.zhang_yeung}, optimizer={self.optimizer}, tolerance=({self.tolerance[0]},{self.tolerance[1]}))"


class MarginalMethod(OptimizationMethod):
    pass


class Cone(MarginalMethod):

    def __init__(
        self,
        optimizer: AbstractOptimizer = SCS(),
    ) -> None:
        """
        Initialises the Cone optimization method for fixed marginal distribution optimization.

        Parameters
        ----------
        optimizer : AbstractOptimizer, optional
            Optimizer to use (default SCS).
        """

        super().__init__()
        self.optimizer = optimizer
        self.method = jl.Cone(optimizer.Optimizer)

    def __repr__(self):
        return f"Cone(optimizer={self.optimizer})"


class Gradient(MarginalMethod):

    def __init__(
        self,
        iterations: int = 10,
        optimizer: AbstractOptimizer = SCS(),
    ) -> None:
        """
        Initialises the Gradient optimization method for fixed marginal distribution optimization.

        Parameters
        ----------
        iterations : int, optional
            Number of iterations to run (default 10).
        optimizer : AbstractOptimizer, optional
            Optimizer to use (default SCS).
        """

        super().__init__()
        self.iterations = iterations
        self.optimizer = optimizer
        self.method = jl.Gradient(convert(jl.Int64, iterations), optimizer.Optimizer)

    def __repr__(self):
        return f"Gradient(iterations={self.iterations}, optimizer={self.optimizer})"


class Ipfp(MarginalMethod):

    def __init__(
        self,
        iterations: int = 1000,
        tolerance: float = 1e-10,
    ) -> None:
        """
        Initialises the Ipfp optimization method for fixed marginal distribution optimization.

        Parameters
        ----------
        iterations : int, optional
            Maximum number of iterations to run (default 1000).
        """

        super().__init__()
        self.iterations = iterations
        self.tolerance = tolerance
        self.method = jl.Ipfp(
            convert(jl.Int64, iterations), convert(jl.Float64, tolerance)
        )

    def __repr__(self):
        return f"Ipfp(iterations={self.iterations})"


def _get_optimizer(optimizer: AnyValue) -> AbstractOptimizer:
    for opt in AVAILABLE_OPTIMIZERS:
        if opt in repr(optimizer):
            return eval(opt)()
    return AbstractOptimizer()


def _pythonize_method(method: AnyValue) -> OptimizationMethod:
    if jl.Base.isa(method, jl.AbstractMarginalMethod):
        if jl.Base.isa(method, jl.Cone):
            optimizer = _get_optimizer(method.optimizer)
            return Cone(optimizer)
        if jl.Base.isa(method, jl.Gradient):
            optimizer = _get_optimizer(method.optimizer)
            return Gradient(method.iterations, optimizer)
        if jl.Base.isa(method, jl.Ipfp):
            return Ipfp(method.iterations, method.tol)
        raise NotImplementedError(
            f"Method: {method} not recognised, make sure the right version of Hordcoin.jl is installed."
        )
    else:
        optimizer = _get_optimizer(method.optimizer)
        tolerance = tuple(method.tolerance)
        zhang_yeung = method.zhang_yeung
        if jl.Base.isa(method, jl.RawPolymatroid):
            return RawPolymatroid(
                zhang_yeung, tolerance, optimizer, method.mle_correction
            )
        if jl.Base.isa(method, jl.GPolymatroid):
            return GPolymatroid(
                zhang_yeung, optimizer, tolerance, GCache(2, method.cache.max_len)
            )
        raise NotImplementedError(
            f"Method: {method} not recognised, make sure the right version of Hordcoin.jl is installed."
        )


class EResult:
    julia_obj = None

    def __init__(self, julia_obj):
        self.julia_obj = julia_obj

    @property
    def entropy(self) -> float:
        assert self.julia_obj is not None, "Accessing uninitialized EResult."
        return self.julia_obj.entropy

    @property
    def joint_probability(self) -> np.ndarray:
        raise NotImplementedError("joint_probability not implemented for EResult")

    @property
    def marginal_entropies(self) -> dict[tuple[int, ...], float]:
        raise NotImplementedError("marginal_entropies not implemented for EResult")

    @property
    def method(self) -> OptimizationMethod:
        assert self.julia_obj is not None, "Accessing uninitialized EResult."
        return _pythonize_method(self.julia_obj.method)


def _format_precalculated_entropies(
    precalculated_entropies: Dict[tuple[int, ...], float] | EResult, dimension: int
):
    if isinstance(precalculated_entropies, EResult):
        assert (
            precalculated_entropies.julia_obj is not None
        ), "Accessing uninitialized EResult."
        if jl.Base.isa(precalculated_entropies.julia_obj, jl.EMFMEResult):
            return precalculated_entropies.julia_obj.marginal_entropies
        else:
            raise ValueError(
                f"Cannot create precalculated_entropies from {jl.Base.typeof(precalculated_entropies.julia_obj)}"
            )

    _precalculated_entropies = {}
    for k, v in precalculated_entropies.items():
        assert len(k) == len(set(k)), f"Repeated dimension index in key ({k})."
        for k1 in k:
            assert 0 < k1 <= dimension, f"Invalid dimension index {k1} in key ({k})."
        assert isinstance(v, float) or np.issubdtype(v, np.floating)
        _precalculated_entropies[convert(jl.Array[jl.Int64], k)] = v

    return convert(jl.Dict, _precalculated_entropies)


class EMResult(EResult):

    def __init__(
        self,
        entropy: float | AnyValue,
        joint_probability: None | np.ndarray = None,
        method: MarginalMethod | None = None,
    ):
        if jl.Base.isa(entropy, jl.EMResult):
            super().__init__(entropy)
        elif isinstance(entropy, AnyValue):
            raise ValueError(f"Cannot create EMResult from {jl.Base.typeof(entropy)}")
        else:
            joint_probability = cast(np.ndarray, joint_probability)
            assert np.issubdtype(joint_probability.dtype, np.floating)
            dimension = len(joint_probability.shape)
            _distribution = convert(jl.Array[jl.Float64, dimension], joint_probability)
            jl_method = method.method if method is not None else jl.nothing
            super().__init__(jl.EMResult(entropy, _distribution, jl_method))

    def __repr__(self):
        return f"EMResult(entropy={self.entropy}, joint_probability={repr(self.joint_probability)}, method={repr(self.method)})"

    @property
    def joint_probability(self) -> np.ndarray:
        assert self.julia_obj is not None, "Accessing uninitialized EMResult."
        return np.array(self.julia_obj.joint_probability)

    @property
    def marginal_entropies(self):
        raise NotImplementedError("marginal_entropies not implemented for EMResult")


class EMFMEResult(EResult):

    def __init__(
        self,
        entropy: float | AnyValue,
        marginal_entropies: None | Dict[tuple[int, ...], float] = None,
        method: EntropyMethod | None = None,
    ):
        if jl.Base.isa(entropy, jl.EMFMEResult):
            super().__init__(entropy)
        elif isinstance(entropy, AnyValue):
            raise ValueError(
                f"Cannot create EMFMEResult from {jl.Base.typeof(entropy)}"
            )
        else:
            marginal_entropies = cast(Dict[tuple[int, ...], float], marginal_entropies)
            dimension = max([len(k) for k in marginal_entropies.keys()])
            _marginal_entropies = _format_precalculated_entropies(
                marginal_entropies, dimension
            )
            jl_method = method.method if method is not None else jl.nothing
            super().__init__(jl.EMFMEResult(entropy, _marginal_entropies, jl_method))

    def __repr__(self):
        return f"EMFMEResult(entropy={self.entropy}, marginal_entropies={self.marginal_entropies}, method={repr(self.method)})"

    @property
    def marginal_entropies(self) -> dict[tuple[int, ...], float]:
        assert self.julia_obj is not None, "Accessing uninitialized EMFMEResult."
        return {
            tuple(k): float(v)
            for k, v in dict(self.julia_obj.marginal_entropies).items()
        }

    @property
    def joint_probability(self):
        raise NotImplementedError("joint_probability not implemented for EMFMEResult")


def _convert_EResult(result: AnyValue) -> EResult:
    if jl.Base.isa(result, jl.EMFMEResult):
        return EMFMEResult(result)
    elif jl.Base.isa(result, jl.EMResult):
        return EMResult(result)
    else:
        raise ValueError(f"Cannot convert {jl.Base.typeof(result)} to EResult")


def _convert_EResultDict(result: Dict[int, AnyValue]) -> Dict[int, EResult]:
    if jl.Base.isa(next(iter(result.values())), jl.EMFMEResult):
        format = EMFMEResult
    elif jl.Base.isa(next(iter(result.values())), jl.EMResult):
        format = EMResult
    else:
        raise ValueError(
            f"Cannot convert {jl.Base.typeof(next(iter(result.values())))} to EResult"
        )

    return {k: format(v) for k, v in result.items()}


def _get_julia_distribution(
    distribution: np.ndarray | EMResult,
) -> Tuple[jl.Array, int, bool]:
    if isinstance(distribution, EMResult):
        assert distribution.julia_obj is not None, "Accessing uninitialized EMResult."
        _distribution = distribution.julia_obj.joint_probability
        dimension = jl.Base.ndims(distribution)
        if jl.Base.isa(distribution, jl.Array[jl.AbstractFloat, dimension]):
            dist_is_float = True
        elif jl.Base.isa(distribution, jl.Array[jl.Integer, dimension]):
            dist_is_float = False
        else:
            raise ValueError(
                f"Cannot optimize a distribution with type '{jl.Base.typeof(distribution.julia_obj)}'."
            )
    elif isinstance(distribution, np.ndarray):
        dimension = len(distribution.shape)
        if np.issubdtype(distribution.dtype, np.floating):
            _distribution = convert(jl.Array[jl.Float64, dimension], distribution)
            dist_is_float = True
        elif np.issubdtype(distribution.dtype, np.integer):
            _distribution = convert(jl.Array[jl.Int64, dimension], distribution)
            dist_is_float = False
        else:
            raise ValueError(
                f"Cannot optimize a distribution with dtype '{distribution.dtype}'."
            )
    else:
        raise ValueError(
            f"Cannot optimize a distribution with type '{type(distribution)}'."
        )

    return _distribution, dimension, dist_is_float


def connected_information(
    distribution: np.ndarray | EMResult,
    orders: np.ndarray | list[int] | int | None = None,
    method: OptimizationMethod | None = None,
    precalculated_entropies: None | dict[tuple[int, ...], float] | EMFMEResult = None,
    full_output: bool = False,
) -> tuple[dict[int, float], dict[int, EResult]]:
    """
    Computes connected information for given joined probability and multiple `orders`. Optional argument `method`
    specifies which method to use for optimization. Default is `Cone()`. Preferred when computing multiple connected
    informations - more efficient.

    Parameters
    ----------
    distribution : np.ndarray
        Joined probability distribution.
    orders : np.ndarray | int
        Orders of connected information to compute.
    method : OptimizationMethod | None, optional
        Method to use for optimization (default None).

    Returns
    -------
    Dict{int, float}
        Computed connected informations.
    """

    _distribution, dimension, dist_is_float = _get_julia_distribution(distribution)

    if isinstance(method, OptimizationMethod):
        if isinstance(method, GPolymatroid) and dist_is_float:
            raise ValueError(
                "Cannot use GPolymatroid method with floating point distribution."
            )
    elif method is None:
        if dist_is_float:
            method = Ipfp()
        else:
            method = RawPolymatroid()
    else:
        raise ValueError(f"Unrecognised method of type '{type(method)}'.")

    extras = {"full_output": convert(jl.Bool, full_output)}
    if precalculated_entropies is not None and isinstance(method, EntropyMethod):
        extras["precalculated_entropies"] = _format_precalculated_entropies(
            precalculated_entropies, dimension
        )

    if orders is None:
        _orders = convert(jl.Vector, np.arange(2, dimension + 1))
    elif isinstance(orders, (np.ndarray, list)):
        _orders = convert(jl.Vector, np.array(orders).astype(int))
    else:
        _orders = convert(jl.Int64, orders)

    CI = jl.connected_information(_distribution, _orders, method.method, **extras)

    return dict(CI[0]), _convert_EResultDict(CI[1])


def maximize_entropy(
    distribution: np.ndarray | EMResult,
    order: int,
    method: OptimizationMethod | None = None,
    precalculated_entropies: None | dict[tuple[int, ...], float] | EMFMEResult = None,
) -> EResult:
    """
    Computes the maximum entropy of a distribution (not a probability distribution) with fixed entropy of marginals of size `order`.

    Parameters
    ----------
    distribution : np.ndarray
        Joined probability distribution.
    order : int
        Size of the marginals to keep fixed.
    method : OptimizationMethod | None, optional
        Method to use for optimization (default None).
    precalculated_entropies : None, optional
        Pre-calculated entropies of the marginals (not implemented yet).

    Returns
    -------
    float
        Computed maximum entropy.
    np.ndarray
        Maximum entropy distribution if `method` is a `MarginalMethod` else None.

    Raises
    ------
    ValueError
        If `method` is not recognised.
    NotImplementedError
        If `precalculated_entropies` is passed (not implemented yet).
    """

    _distribution, dimension, dist_is_float = _get_julia_distribution(distribution)

    if isinstance(method, OptimizationMethod):
        if isinstance(method, GPolymatroid) and dist_is_float:
            raise ValueError(
                "Cannot use GPolymatroid method with floating point distribution."
            )
    elif method is None:
        if dist_is_float:
            method = Ipfp()
        else:
            method = RawPolymatroid()
    else:
        raise ValueError(f"Unrecognise method of type '{type(method)}'.")

    _order = convert(jl.Int64, order)

    extras = {}
    if precalculated_entropies is not None and isinstance(method, EntropyMethod):
        extras["precalculated_entropies"] = _format_precalculated_entropies(
            precalculated_entropies, dimension
        )

    max_ent = jl.maximize_entropy(_distribution, _order, method.method, **extras)
    return _convert_EResult(max_ent)


def distribution_entropy(distribution: np.ndarray) -> float:
    """
    Compute the information entropy of a discrete probability distribution.

    Parameters
    ----------
    distribution : np.ndarray
        Discrete probability distribution (not necessarily normalized).

    Returns
    -------
    float
        Information entropy of the probability distribution in bits.

    Notes
    ----
    The entropy is computed as the negative sum of each probability value
    multiplied by its logarithm (base 2).

    Examples
    --------
    >>> DistributionEntropy([0.1, 0.4, 0.5])
    1.360964047443681
    """
    dimension = len(distribution.shape)
    _distribution = convert(jl.Array[jl.Float64, dimension], distribution)
    return jl.distribution_entropy(_distribution)


def precompute_entropies(
    distribution: np.ndarray, method: OptimizationMethod | None = None
) -> Dict[tuple[int, ...], float]:
    """
    Compute the entropies of all the marginals of a distribution.

    Parameters
    ----------
    distribution : np.ndarray
        Discrete probability distribution (not necessarily normalized).
    method : OptimizationMethod | None, optional
        Method to use for optimization (default None).

    Returns
    -------
    EFMEResult
        Object containing the entropies of the marginals.

    Raises
    ------
    ValueError
        If `method` is not recognised or Grassberger correction is required
        for normalised distributions.
    """

    _distribution, dimension, dist_is_float = _get_julia_distribution(distribution)

    if isinstance(method, OptimizationMethod):
        if isinstance(method, GPolymatroid) and dist_is_float:
            raise ValueError(
                "Cannot use GPolymatroid method with floating point distribution."
            )
    elif method is None:
        if dist_is_float:
            method = RawPolymatroid()
        else:
            method = GPolymatroid()
    else:
        raise ValueError(f"Unrecognise method of type '{type(method)}'.")

    return {
        tuple(k): float(v)
        for k, v in dict(jl.precompute_entropies(_distribution, method.method)).items()
    }
