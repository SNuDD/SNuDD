"""Earth Matter effects for Neutrino Oscillations with NSI."""



from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, Callable, Sequence, Optional
from snudd.nsi import oscillation as osc

# Keep regular numpy too
import numpy as np

# --- Backend selection (NumPy or JAX) ---
try:
    # must be BEFORE jax import
    import os
    # force CPU backend to avoid errors with unsupported complex operations on GPU/TPU; 
    # remove this line if you want to use JAX on GPU/TPU and ensure your JAX version supports complex numbers on that backend
    os.environ["JAX_PLATFORM_NAME"] = "cpu" 
    import jax.numpy as jnp
    from jax import jit, lax
    USE_JAX = True
    print("JAX is available. Using JAX for Earth matter evolution.")
except ImportError:
    import numpy as jnp  # fallback alias
    USE_JAX = False


def jitify(f):
    """Utility to JIT-compile a function if JAX is available, otherwise return it unchanged."""
    return jit(f) if USE_JAX else f


# --- Earth evolution methods ---
# "exact"   : eigendecomposition per slice + ordered product of slice propagators
# "magnus1" : first-order Magnus expansion (single eigendecomposition, fastest)
# "magnus2" : Magnus expansion including the second-order commutator term
EVOLUTION_METHODS = ("exact", "magnus1", "magnus2")


def _resolve_method(method) -> str:
    """
    Normalise the `method` argument.
    Booleans are accepted for backward compatibility with the old `fast` flag:
    False -> "exact", True -> "magnus1".
    """
    if isinstance(method, (bool, np.bool_)):
        return "magnus1" if method else "exact"
    if method not in EVOLUTION_METHODS:
        raise ValueError(f"Unknown evolution method {method!r}; choose one of {EVOLUTION_METHODS}")
    return method




# ---------- Constants (natural units) ----------
CF = 5.06773e18         # km -> GeV^-1
s2GFNa = 7.6326e-23      # Sqrt[2]  UC[GF *NA *cm^-3, GeV ]
RE_KM, ATM_KM = 6371.0, 15.0


# ---------- Interfaces ----------
class EarthModel(Protocol):
    def rhoYe_gcm3(self, r_over_RE):
        """
        Return Ye * rho(r) in g/cm^3 for a vector of r/RE ∈ [0,1].
        This allows for efficient vectorized evaluation along the neutrino trajectory.
        Must accept scalar OR ndarray input and return same shape output.
        """
        ...

# 1) Direct callable hook ------------------------------------------------------
@dataclass
class CallableEarth(EarthModel):
    f: Callable[[float], float]   # f(r_over_RE) -> Ye*rho [g/cm^3] 

    def rhoYe_gcm3(self, r_over_RE):
        """
        Supports scalar or ndarray inputs.

        Strategy:
        - Convert input to numpy array
        - Apply clipping elementwise
        - Apply user function elementwise
        """
        # Restrict to [0,1]
        r = np.clip(r_over_RE, 0.0, 1.0)

        # If f is not vectorized → apply it elementwise safely
        return np.array([self.f(x) for x in np.ravel(r)]).reshape(np.shape(r))
    


# 2) Layered polynomial (PREM-like) -------------------------------------------
@dataclass
class LayeredPolyEarth(EarthModel):
    """
    User supplies:
      - xr_km: layer boundaries (km), monotonically increasing (len L+1)
      - coeffs: list of (a,b,c,d) for each layer (len L), evaluated in r = (radius / RE)
      - Ye_core, Ye_mantle: piecewise-constant Ye (or pass a custom Ye(r/RE) via ye_fn)
    """
    xr_km:      Sequence[float]
    coeffs:     Sequence[tuple]  # [(a,b,c,d), ...] one per layer
    Ye_core:    float = 0.466
    Ye_mantle:  float = 0.494
    ye_fn:      Optional[Callable[[float], float]] = None  # overrides Ye_core/mantle if given

    def __post_init__(self):
        xr = np.asarray(self.xr_km, dtype=float)
        if not (np.all(np.isfinite(xr)) and np.all(np.diff(xr) > 0)):
            raise ValueError("xr_km must be strictly increasing and finite")
        if len(self.coeffs) != len(xr) - 1:
            raise ValueError("coeffs length must be len(xr_km)-1")
        self.coeffs_arr = np.asarray(self.coeffs)
        self.xr = xr
        self.RE_KM = 6371.0   # Earth radius in km; used for r/RE conversion in rhoYe_gcm3


    def _Ye(self, r):
        """Determine electron density Ye for given r; if ye_fn is given, it overrides the core/mantle split."""
        if self.ye_fn is not None:            
            Ye = self.ye_fn(r)   # must support arrays        
        else:            
            # default: core vs mantle split at r = 0.546 like classic PREM usage
            r_thr = 0.546
            Ye = np.where(r <= r_thr, self.Ye_core, self.Ye_mantle)

        return Ye
    

    def rhoYe_gcm3(self, r_over_RE):
        """Vectorised version of rhoYe_gcm3 for array inputs. Computes Ye*rho for each r/RE in the input array."""
        # Restrict to [0,1] and convert to km
        r = np.clip(r_over_RE, 0.0, 1.0)
        R_km = r * self.RE_KM

        # vectorised layer index calculation; right-edge binning; clamp to last layer
        k = np.searchsorted(self.xr, R_km, side="right") - 1
        k = np.clip(k, 0, len(self.xr) - 2)

        # Get polynomial coefficients for each r; shape (len(r), 4)
        coeffs = self.coeffs_arr  
        a = coeffs[k, 0]
        b = coeffs[k, 1]
        c = coeffs[k, 2]
        d = coeffs[k, 3]

        rho = a + b*r + c*r*r + d*r*r*r  # g/cm^3 (mass density)

        return self._Ye(r) * rho
    

# 3) Tabulated profile with spline --------------------------------------------
class TabulatedEarth(EarthModel):
    """
    Provide tabulated radius and Ye*rho values:
      - r_nodes: array of r/RE in [0,1]
      - rhoYe_nodes: array of Ye*rho (g/cm^3)
    Uses a monotone cubic spline (PCHIP-like) via numpy interp fallback + local slopes.
    """
    def __init__(self, r_nodes: Sequence[float], rhoYe_nodes: Sequence[float]):
        r = np.asarray(r_nodes, dtype=float)
        y = np.asarray(rhoYe_nodes, dtype=float)
        if r.ndim != 1 or y.ndim != 1 or len(r) != len(y) or len(r) < 2:
            raise ValueError("r_nodes and rhoYe_nodes must be 1D, same length >=2")
        if np.any((r < 0) | (r > 1)) or np.any(~np.isfinite(y)) or np.any(~np.isfinite(r)):
            raise ValueError("r_nodes must be in [0,1] and finite; rhoYe_nodes finite")
        order = np.argsort(r)
        self.r = r[order]
        self.y = y[order]

    
    def rhoYe_gcm3(self, r_over_RE):        
        """
        np.interp already supports arrays. No scalar casting.     
        """        
        r = np.clip(r_over_RE, 0.0, 1.0) 
        # simple, safe interpolation; replace with scipy PchipInterpolator if you like       
        return np.interp(r, self.r, self.y)
    


# 4) Pre-defined PREM --------------------------------------------
        
xr_km_PREM = [0., 1221.5, 3480.0, 5701.0, 5771.0, 5971.0, 6151.0,
               6346.6, 6356.0, 6368.0, 6371.0, 6371.0 + 15.0]  # PREM boundaries
coeffs_PREM = [
    (13.0885,  0.0,    -8.8381,  0.0),     # layer 1: a,b,c,d in r = R/RE
    (12.5815, -1.2638, -3.6426, -5.528),   # layer 2
    (7.9565,  -6.4761,  5.5283, -3.0807),  # ...
    (5.3197,  -1.4836,  0.0,      0.0),
    (11.2494, -8.0298,  0.0,      0.0),
    (7.1089,  -3.8045,  0.0,      0.0),
    (2.6910,   0.6924,  0.0,      0.0),
    (2.9,      0.0,     0.0,      0.0),
    (2.6,      0.0,     0.0,      0.0),
    (1.02,     0.0,     0.0,      0.0),
    (0.000,    0.0,     0.0,      0.0),
]

# Predefined PREM model instance
PREMmodel = LayeredPolyEarth(xr_km=xr_km_PREM, coeffs=coeffs_PREM, Ye_core=0.466, Ye_mantle=0.494)







def _core_evolution_kernel(H, dxs, tRad):
    """
    Core matter Hamiltonian eigen-decomposition and evolution kernel.
     - H: (N_E, Nst, 3, 3) array of Hamiltonians for each energy and slice
     - dxs: (Nst,) array of slice widths in units of tRad
     - tRad: total path length in units of tRad
    Returns:
     - S: (N_E, 3, 3) array of final evolution matrices S[n] = M[n,0] @ M[n,1] @ ... @ M[n,Nst-1]
    Note: this function is JIT-compiled with JAX if available, otherwise runs with NumPy. 
    """

    # ------------------------------------------------------------------ #
    # Batched eigendecomposition — one call for all N·Nst matrices
    # Returns (N_E, Nst, 3) eigenvalues and (N_E, Nst, 3, 3) eigenvectors
    # ------------------------------------------------------------------ #
    Em, Um = jnp.linalg.eigh(H)                 

    # ------------------------------------------------------------------ #
    # Phase factors: exp(-i · Em · tRad · dx_k)
    # Shape: (N_E, Nst, 3)
    # ------------------------------------------------------------------ #
    phase = jnp.exp(-1j * Em * tRad * dxs[None, :, None])

    # Build evolution matrices: M[n,k] = Um[n,k] @ diag(phase[n,k]) @ Um†[n,k]
    # M[n,k,i,j] = Σ_a  Um[n,k,i,a] · phase[n,k,a] · Um*[n,k,j,a]
    # Shape M: (N, Nst, 3, 3)
    M = jnp.einsum('nkia,nka,nkja->nkij', Um, phase, jnp.conj(Um))

    # --- Multiply evolution matrices along slices ---
    # This is the bottleneck step. We want S[n] = M[n,0] @ M[n,1] @ ... @ M[n,Nst-1].
    # A naive loop is O(N_E * Nst), but we can do better with a parallel scan (prefix product) in O(N_E * log(Nst)) time.
    if USE_JAX:
        # Fast associative scan (parallel)
        def matmul(a, b):
            return a @ b

        S = lax.associative_scan(matmul, M, axis=1)
        return S[:, -1] # the last element of the scan is the full product
    
    else:
        # Fallback: your existing scan
        # If odd number of slices, save the last one to multiply back later
        while M.shape[1] > 1:
            if M.shape[1] % 2 == 1:
                last = M[:, -1:] # shape (N, 1, 3, 3)
                M    = M[:, :-1] # shape (N, Nst-1, 3, 3)
            else:
                last = None
                
            # Multiply pairs of adjacent slices
            M = np.matmul(M[:, 0::2], M[:, 1::2])

            if last is not None:
                M = np.concatenate([M, last], axis=1)
            
        return M[:, 0]


# JIT-compile the core evolution kernel for speed if JAX is available
_core_evolution_kernel = jitify(_core_evolution_kernel)




def _magnus_evolve(H, dxs, tRad, order: int = 1):
    """
    Approximate evolution with the Magnus expansion, S ≈ exp(-i · (Ω1 + Ω2)).
        Ω1 = ∫ H(t) dt                         ≈ tRad   · Σ_k H_k dx_k
        Ω2 = -i/2 ∫∫_{t1>t2} [H(t1), H(t2)]    ≈ tRad^2 · (i/2) Σ_{k>l} [H_k, H_l] dx_k dx_l
    (slice k>l is traversed *earlier*, matching S = M_0 @ M_1 @ ... @ M_{Nst-1}.)

     - H:     (N_E, Nst, 3, 3) Hamiltonians in GeV for each energy and slice
     - dxs:   (Nst,) slice widths as fractions of tRad
     - tRad:  path-length unit in GeV^-1
     - order: 1 (first-order term only) or 2 (include the commutator term)
    Returns:
     - S: (N_E, 3, 3) evolution matrices
    """
    if order not in (1, 2):
        raise ValueError(f"Magnus order must be 1 or 2, got {order!r}")

    # Work with Ω/tRad (units of GeV); multiply by tRad in the phase at the end.
    A = H * dxs[None, :, None, None]                       # (N_E, Nst, 3, 3)
    Omega = A.sum(axis=1).astype(np.complex128)             # Ω1 / tRad

    if order == 2:
        # Σ_{k>l} [A_k, A_l] = Σ_k [A_k, C_k] with C_k = Σ_{l<k} A_l (exclusive cumsum).
        # O(Nst) and fully vectorised instead of a double Python loop.
        C = np.cumsum(A, axis=1) - A
        comm = A @ C - C @ A                                # (N_E, Nst, 3, 3), anti-Hermitian
        # Ω2 / tRad = tRad · (i/2) Σ_k [A_k, C_k]  -- the extra tRad restores the dimension
        Omega = Omega + 0.5j * tRad * comm.sum(axis=1)

    Em, Um = np.linalg.eigh(Omega)                          # (N_E,3), (N_E,3,3)
    phase  = np.exp(-1j * Em * tRad)
    return np.einsum('nia,na,nja->nij', Um, phase, Um.conj())


class EarthProbEvolve:
    """
    Evolve neutrino density matrix through Earth matter for 
    given oscillation parameters, NSI model, and Earth density profile.
    """
    def __init__(self,  model, osc_params=osc.osc_params_best, 
                 earthmodel: Optional[EarthModel] = None, Nst: int = 50, Nav: int = 50,
                 method: str = "exact"):
        self.osc_params = osc_params
        self.U = osc.UPMNS(self.osc_params)
        self.U_conj = self.U.conj()
        self.model= model
        self.earthmodel = earthmodel  # can be any EarthModel
        self.Nst = int(Nst); self.Nav = int(Nav)
        self.ERad = CF * RE_KM
        self.ARad = CF * ATM_KM
        self.tRad = self.ERad + self.ARad
        self._Vf = None
        self.method = method   # default evolution method; can be changed at runtime
        
    def _V_matrix(self):    
        # Cache the V matrix since it doesn't depend on energy; only on the NSI parameters.
        if self._Vf is None:        
            Vf = np.zeros((3,3), dtype=np.complex128)        
            Vf[0,0] = 1.0        
            self._Vf = Vf + self.model.eps_matrix    
        return self._Vf
    
    def _precompute_slices(self, cnadir: float):
        """
        Precompute slice geometry and density averages for a given cnadir.
        These depend only on the trajectory, not on energy.
        Returns t1, step_sizes (Nst,), Vav (Nst,).
        """
        t1 = (self.ERad * cnadir
            + np.sqrt(max(0.0, self.tRad**2 - self.ERad**2 * (1 - cnadir**2)))
            ) / self.tRad

        k      = np.arange(self.Nst)
        xmins  = t1 * k       / self.Nst          # (Nst,)
        xmaxs  = t1 * (k + 1) / self.Nst          # (Nst,)
        dxs    = xmaxs - xmins                    # (Nst,)

        # Sample points inside each slice: shape (Nst, Nav+1)
        l  = np.arange(self.Nav + 1)
        xi = xmins[:, None] + dxs[:, None] * l[None, :] / (self.Nav + 1)

        # Vectorised r/RE — inline the geometry formula to avoid a Python loop
        norm        = 1.0 / (RE_KM + ATM_KM)
        root_common = np.sqrt(max(0.0, 1.0 - (norm * RE_KM)**2 * (1 - cnadir**2)))
        r_over_RE   = (np.sqrt(np.maximum(0.0, 1 + xi**2 - 2 * xi * root_common))
                    / (norm * RE_KM))           # (Nst, Nav+1)

        # rhoYe evaluation — earthmodel must accepts ndarray input and return array output for this to be efficient
        rhoYe = self.earthmodel.rhoYe_gcm3(r_over_RE)   # (Nst, Nav+1)
        Vav   = rhoYe.mean(axis=1)                      # (Nst,)

        return t1, dxs, Vav
    
    

    @property
    def method(self) -> str:
        return self._method

    @method.setter
    def method(self, value):
        self._method = _resolve_method(value)

    def S_matrix_batch(self, enus_GeV: np.ndarray, cnadir: float, method: Optional[str] = None) -> np.ndarray:
        """
        Compute the (N_E, 3, 3) array of S-matrices for N_E energies at fixed cnadir.
        method: "exact", "magnus1" or "magnus2". None uses self.method.
        """
        method = self.method if method is None else _resolve_method(method)
        # Neutrino energies must be in GeV for the Hamiltonian construction; ensure correct type and shape
        Enus = np.asarray(enus_GeV, dtype=float)
        N_E  = len(Enus)

        # For cos(nadir) <= 0 (no matter crossing), return identity matrices immediately
        if cnadir <= 0:
            return np.broadcast_to(np.eye(3, dtype=np.complex128), (N_E, 3, 3)).copy()

        _, dxs, Vav = self._precompute_slices(cnadir)    # (Nst,), (Nst,)

        # ------------------------------------------------------------------ #
        # Build Hv(E) for all N_E energies at once
        # Hv[n] = U @ diag(0, dm12/2E, dm31/2E) @ U†
        # ------------------------------------------------------------------ #
        U      = self.U
        U_conj = self.U_conj    
        dm12   = self.osc_params.delta_m12
        dm31   = self.osc_params.delta_m31

        diag_vals          = np.zeros((N_E, 3))
        diag_vals[:, 1]    = dm12 / (2 * Enus)
        diag_vals[:, 2]    = dm31 / (2 * Enus)

        # Hv[n,i,j] = Σ_a  U[i,a] · diag_vals[n,a] · U*[j,a]
        Hv = np.einsum('ia,na,ja->nij', U, diag_vals, U_conj)   # (N_E, 3, 3)

        # ------------------------------------------------------------------ #
        # Full Hamiltonian: H[n,k] = Hv[n] + s2GFNa·Vav[k]·Vf
        # shape: (N_E, Nst, 3, 3)
        # ------------------------------------------------------------------ #
        Vf = self._V_matrix()                                        # (3, 3)
        H  = (Hv[:, None, :, :]
            + (s2GFNa * Vav)[None, :, None, None] * Vf[None, None, :, :])
        
        # ------------------------------------------------------------------ #
        # Compute matter evolution S-matrices for all energies at once 
        # ------------------------------------------------------------------ #
        if method == "magnus1":
            return _magnus_evolve(H, dxs, self.tRad, order=1)
        elif method == "magnus2":
            return _magnus_evolve(H, dxs, self.tRad, order=2)
        
        else:
            # Exact but slower: eigendecomposition + scan. JIT-compiled with JAX if available for speed.
            if USE_JAX:
                H_backend   = jnp.array(H)
                dxs_backend = jnp.array(dxs)
            # Otherwise, keep as NumPy arrays
            else:
                H_backend   = H
                dxs_backend = dxs

            return np.array(_core_evolution_kernel(H_backend, dxs_backend, self.tRad))

        

    def evolve_rhosolar(self, rho_solar, enus_GeV, cnadir, method: Optional[str] = None):
        """
        rho_solar : (N_E, 3, 3) complex
        enus_GeV  : (N_E,) energies
        cnadir      : scalar cos(nadir)
        method      : "exact", "magnus1", "magnus2" or None (use self.method)
        Returns rho_earth : (N_E, 3, 3)
        """
        S    = self.S_matrix_batch(np.asarray(enus_GeV), cnadir, method)   # (N_E, 3, 3)
        Sdag = np.swapaxes(S.conj(), -1, -2)
        return np.matmul(np.matmul(S, rho_solar), Sdag)
