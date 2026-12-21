.. _gram-boosting:

Gram-matrix backend for L2 boosting
===================================

:func:`eelbrain.boosting` uses the original residual-scanning solver by
default. For squared L2 loss, ``backend='gram'`` selects an alternative that
implements the same coordinate updates and stopping rules from precomputed
second-order statistics::

    result = eelbrain.boosting(
        y,
        x,
        0.0,
        0.5,
        error='l2',
        backend='gram',
    )

The Gram backend does not support ``error='l1'``. It preserves Eelbrain's
normalization, basis functions, cross-validation splits, segment padding,
selective stopping, rollback, kernel aggregation, and fit evaluation.

When to use it
--------------

The backend is intended for long time series with many response targets and a
moderate number of predictor-lag coefficients. It is particularly useful when
boosting takes many iterations, because the setup statistics are shared by all
response targets in a split. The original backend can be faster for small fits.

Let *T* be the number of samples, *P* the number of predictor-lag
coefficients, and *V* the number of response targets. Constructing a dense
lagged design costs and stores approximately ``O(T P)`` values. Gram
construction costs approximately ``O(T P**2)`` and the matrices require
``O(P**2)`` memory. Initial response cross-products cost approximately
``O(T P V)``. Candidate selection and each accepted cross-product update then
cost ``O(P)`` per iteration and target, instead of scanning the time dimension
for every candidate. Response targets are processed in chunks to bound
temporary memory, but the first implementation still holds two dense lagged
designs for each split.

Floating-point behavior
-----------------------

In exact arithmetic the two L2 backends evaluate the same candidates. Gram
matrix multiplication changes the order of floating-point operations, so
nearly tied candidates can be selected in a different order. This can change
the sparse coefficient path while producing an effectively equivalent model.
Results should therefore be compared through coefficients, held-out
predictions, and fit metrics with tolerances appropriate for the data; bitwise
identity is not guaranteed.

Mathematical formulation
------------------------

For a lagged design matrix ``A`` with shape ``(T, P)``, response ``y``, and
coefficient vector ``h``, define::

    y_hat = A @ h
    r = y - A @ h
    E(h) = r.T @ r

Expanding the squared error gives::

    E(h) = y.T @ y - 2 h.T @ A.T @ y + h.T @ A.T @ A @ h

With ``G = A.T @ A`` and ``q = A.T @ r``, changing coefficient *j* by
``s`` (``+delta`` or ``-delta``) produces::

    E_new = E - 2 s q[j] + s**2 G[j, j]

After accepting that candidate, the residual cross-product is updated without
reconstructing the residual time series::

    q_new = q - s G[:, j]

Eelbrain segment semantics
--------------------------

The single-design equations above are insufficient at cross-validation
boundaries. The original solver evaluates candidate predictor values using the
training segments, but updates its residual over the combined training and
validation segment list. The Gram backend therefore keeps three designs:

``A_c``
    Candidate design on training segments.
``A_u``
    Residual-update design, restricted to training rows.
``A_v``
    The same residual-update design, restricted to validation rows.

The sufficient statistics are::

    D_c  = diag(A_c.T @ A_c)
    Q_cu = A_c.T @ A_u
    Q_u  = A_u.T @ A_u
    Q_v  = A_v.T @ A_v

    q_c = A_c.T @ r_u
    q_u = A_u.T @ r_u
    q_v = A_v.T @ r_v

Candidate selection uses ``E_u``, ``q_c``, and ``D_c``. An accepted update
uses the pre-update values of ``q_u[j]`` and ``q_v[j]``::

    E_u_new = E_u - 2 s q_u[j] + s**2 Q_u[j, j]
    E_v_new = E_v - 2 s q_v[j] + s**2 Q_v[j, j]

    q_c_new = q_c - s Q_cu[:, j]
    q_u_new = q_u - s Q_u[:, j]
    q_v_new = q_v - s Q_v[:, j]

The Cython core stores ``Q_cu.T``, ``Q_u.T``, and ``Q_v.T`` in C-contiguous
arrays. Thus mathematical column *j*, required by each update, is accessed as
a contiguous row.

Notation-to-code mapping
------------------------

=======================  =================================  =====================
Symbol                   Code variable                      Shape
=======================  =================================  =====================
``A_c``                  ``candidate_design``               ``(T_u, P)``
``A_u``                  ``update_design[training_positions]`` ``(T_u, P)``
``A_v``                  ``update_design[validation_positions]`` ``(T_v, P)``
``y``                    ``training_response``              ``(T_u, V_chunk)``
``h``                    ``h`` / ``weights``                ``(P,)`` / ``(V, P)``
``r``                    represented by ``q`` and ``E``     not materialized
``D_c``                  ``candidate_diagonal``             ``(P,)``
``Q_cu.T``               ``candidate_update_rows``          ``(P, P)``
``Q_u.T``                ``training_gram_rows``             ``(P, P)``
``Q_v.T``                ``validation_gram_rows``           ``(P, P)``
``q_c``                  ``candidate_q``                    ``(V_chunk, P)``
``q_u``                  ``training_q``                     ``(V_chunk, P)``
``q_v``                  ``validation_q``                   ``(V_chunk, P)``
``E_u``                  ``training_error``                 scalar per target
``E_v``                  ``validation_error``               scalar per target
=======================  =================================  =====================

The notation follows the implementation specification. No separate local
technical-report source was available when this documentation was written; the
symbols should be checked against the final report notation before publication.
