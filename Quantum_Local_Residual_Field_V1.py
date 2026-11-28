# Quantum_Local_Residual_Field



from pathlib import Path
from itertools import combinations
from math import comb
import csv
import random
import time

import numpy as np
from numba import njit, prange, set_num_threads
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)
set_num_threads(4)

 

FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_2986.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_plus_1742.csv"),
)



N = 39
K = 7
WARMUP = 64

HALF_LIVES = (12.0, 36.0)
REGULARIZATIONS = (0.01, 0.001)

GLOBAL_RATE = 0.08
GLOBAL_REG = 0.001

GRAD_TOL = 2e-5
MAX_ITER = 300
DETAILS = False


def read_csv(path):
    rows = []

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
        except csv.Error:
            dialect = csv.excel

        for line_number, row in enumerate(csv.reader(stream, dialect), 1):
            row = [cell.strip() for cell in row if cell.strip()]
            if not row:
                continue

            if len(row) != K:
                raise ValueError(
                    f"Red {line_number}: potrebno je sedam brojeva."
                )

            try:
                values = [int(cell) for cell in row]
            except ValueError as exc:
                raise ValueError(
                    f"Red {line_number}: CSV mora biti bez zaglavlja."
                ) from exc

            if (
                len(set(values)) != K
                or min(values) < 1
                or max(values) > N
            ):
                raise ValueError(
                    f"Red {line_number}: neispravna kombinacija."
                )

            rows.append(sorted(value - 1 for value in values))

    draws = np.asarray(rows, dtype=np.int64)
    if len(draws) < 150:
        raise ValueError("Potrebno je najmanje 150 istorijskih kola.")

    return draws


def indicators(draws):
    result = np.zeros((len(draws), N), dtype=np.float64)
    result[np.arange(len(draws))[:, None], draws] = 1.0
    return result


def count_grid(k):
    grid = []
    lookup = np.full((k + 1, k + 1), -1, dtype=np.int64)

    for first in range(k + 1):
        for second in range(k - first + 1):
            third = k - first - second
            lookup[first, second] = len(grid)
            grid.append((first, second, third))

    return np.asarray(grid, dtype=np.int64), lookup


def learn_groups(prefix):
    """
    Grupe se odredjuju samo iz pocetnih WARMUP kola.
    Posle toga ostaju fiksne.

    Lokalni doprinos je iskljucen pre dostupnosti ovog prefiksa.
    Grupe ne predstavljaju numericke zone brojeva.
    """
    observations = indicators(prefix)

    left = observations[:-1].copy()
    right = observations[1:].copy()
    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)

    covariance = left.T @ right / len(left)
    symmetric = 0.5 * (covariance + covariance.T)

    projector = np.eye(N) - np.ones((N, N)) / N
    symmetric = projector @ symmetric @ projector

    values, vectors = np.linalg.eigh(symmetric)
    chosen = np.argsort(-np.abs(values), kind="stable")[:2]

    if np.max(np.abs(values[chosen])) <= 1e-12:
        raise ValueError("Pocetna istorija nema razlucivu strukturu.")

    points = vectors[:, chosen] * np.sqrt(
        np.abs(values[chosen])
    )[None, :]

    # Deterministicki izbor pocetnih centara.
    first = int(np.argmax(np.sum(points * points, axis=1)))
    centers = [points[first].copy()]

    for _ in range(2):
        distance = np.min(
            np.sum(
                (points[:, None, :] - np.asarray(centers)[None, :, :]) ** 2,
                axis=2,
            ),
            axis=1,
        )
        centers.append(points[int(np.argmax(distance))].copy())

    centers = np.asarray(centers)
    previous = np.full(N, -1, dtype=np.int64)

    for _ in range(100):
        distances = np.sum(
            (points[:, None, :] - centers[None, :, :]) ** 2,
            axis=2,
        )
        labels = np.argmin(distances, axis=1).astype(np.int64)

        sizes = np.bincount(labels, minlength=3)
        for empty in np.flatnonzero(sizes == 0):
            eligible = np.flatnonzero(sizes[labels] > 1)
            residual = distances[eligible, labels[eligible]]
            index = int(eligible[int(np.argmax(residual))])

            sizes[labels[index]] -= 1
            labels[index] = empty
            sizes[empty] += 1

        if np.array_equal(labels, previous):
            return np.ascontiguousarray(labels)

        previous = labels.copy()
        for group in range(3):
            centers[group] = points[labels == group].mean(axis=0)

    raise RuntimeError("Pocetno grupisanje nije konvergiralo.")


@njit
def global_terms(beta, features, groups, grid, k):
    """
    Globalna amplituda je proporcionalna:
        exp(0.5 * suma_i h_i).

    e_k(exp(h)) tacno normalizuje sve k-podskupove.
    """
    n = len(features)
    h = np.empty(n, dtype=np.float64)
    dh = np.empty((n, 2), dtype=np.float64)

    elementary = np.zeros(k + 1, dtype=np.float64)
    derivative = np.zeros((k + 1, 2), dtype=np.float64)
    group_elementary = np.zeros((3, k + 1), dtype=np.float64)

    elementary[0] = 1.0
    for group in range(3):
        group_elementary[group, 0] = 1.0

    for i in range(n):
        value = np.tanh(
            beta[0] * features[i, 0] + beta[1] * features[i, 1]
        )
        h[i] = 0.5 * value

        for j in range(2):
            dh[i, j] = (
                0.5 * (1.0 - value * value) * features[i, j]
            )

        weight = np.exp(h[i])

        for order in range(min(k, i + 1), 0, -1):
            for j in range(2):
                derivative[order, j] += weight * (
                    derivative[order - 1, j]
                    + elementary[order - 1] * dh[i, j]
                )
            elementary[order] += weight * elementary[order - 1]

        group = groups[i]
        for order in range(k, 0, -1):
            group_elementary[group, order] += (
                weight * group_elementary[group, order - 1]
            )

    normalizer = elementary[k]
    probabilities = np.empty(len(grid), dtype=np.float64)

    for index in range(len(grid)):
        c0, c1, c2 = grid[index]
        probabilities[index] = (
            group_elementary[0, c0]
            * group_elementary[1, c1]
            * group_elementary[2, c2]
            / normalizer
        )

    return h, dh, normalizer, derivative[k], probabilities


def global_sequence(draws, groups):
    """
    Prequential ucenje:
      1. formira predikciju iz dostupne istorije;
      2. zatim vidi naredni ishod;
      3. tek tada azurira globalne parametre.

    Buduci ishodi ne menjaju vec sacuvane predikcije.
    """
    observations = indicators(draws)
    grid, lookup = count_grid(K)
    length = len(draws)

    h_history = np.empty((length, N), dtype=np.float64)
    probabilities = np.empty((length, len(grid)), dtype=np.float64)
    base_losses = np.empty(length - 1, dtype=np.float64)
    observed_counts = np.empty(length, dtype=np.int64)

    for t, draw in enumerate(draws):
        counts = np.bincount(groups[draw], minlength=3)
        observed_counts[t] = lookup[counts[0], counts[1]]

    beta = np.zeros(2, dtype=np.float64)
    accumulator = np.full(2, 1e-4, dtype=np.float64)

    fast = observations[0].copy()
    slow = observations[0].copy()
    previous = observations[0].copy()

    fast_rate = 1.0 - np.exp(-np.log(2.0) / 8.0)
    slow_rate = 1.0 - np.exp(-np.log(2.0) / 32.0)

    for t, observed in enumerate(observations):
        fast += fast_rate * (observed - fast)
        slow += slow_rate * (observed - slow)

        features = np.column_stack((
            np.tanh(8.0 * (fast - slow)),
            observed - previous,
        ))
        previous = observed.copy()

        h, dh, normalizer, dz, count_probabilities = global_terms(
            beta, features, groups, grid, K
        )

        if (
            not np.isfinite(normalizer)
            or normalizer <= 0
            or not np.isclose(count_probabilities.sum(), 1.0, atol=2e-10)
        ):
            raise FloatingPointError("Globalna normalizacija nije ispravna.")

        count_probabilities /= count_probabilities.sum()
        h_history[t] = h
        probabilities[t] = count_probabilities

        if t == length - 1:
            break

        target = draws[t + 1]
        base_losses[t] = np.log(normalizer) - h[target].sum()

        gradient = dz / normalizer - dh[target].sum(axis=0)
        gradient += GLOBAL_REG * beta

        accumulator += gradient * gradient
        beta -= GLOBAL_RATE * gradient / np.sqrt(accumulator)

        if not np.all(np.isfinite(beta)):
            raise FloatingPointError("Globalni parametri nisu finitni.")

    with np.errstate(divide="ignore"):
        log_probabilities = np.log(probabilities)

    return {
        "h": h_history,
        "p": probabilities,
        "logp": np.ascontiguousarray(log_probabilities),
        "loss": base_losses,
        "observed": observed_counts,
        "grid": grid,
        "lookup": lookup,
        "groups": groups,
    }


def local_feature_sequence(data, half_life, warmup=WARMUP):
    """
    Jedno dvokomponentno polje prima zajednicke inovacije iz:
      - dva kontrasta grupa;
      - tri parna pokazatelja;
      - promene u odnosu na prethodno kolo.

    Odziv svih pokazatelja na isto polje dobija se iz njihovih
    kovarijansi pod globalnom predikcijom.
    """
    grid = data["grid"].astype(np.float64)
    count = len(grid)
    length = len(data["p"])

    uv = np.column_stack((
        (grid[:, 0] - grid[:, 1]) / K,
        (grid[:, 0] + grid[:, 1] - 2.0 * grid[:, 2])
        / (np.sqrt(3.0) * K),
    ))

    denominator = K * (K - 1)
    pair_features = np.column_stack((
        grid[:, 0] * (grid[:, 0] - 1.0) / denominator,
        grid[:, 1] * (grid[:, 1] - 1.0) / denominator,
        grid[:, 0] * grid[:, 1] / denominator,
    ))

    features = np.zeros((length, count, 4), dtype=np.float64)
    field = np.zeros(2)
    previous_field = np.zeros(2)
    decay = np.exp(-np.log(2.0) / half_life)

    for t in range(length):
        if t < warmup - 1:
            continue

        change = field - previous_field

        features[t, :, 0] = 6.0 * field[0] * uv[:, 0]
        features[t, :, 1] = 6.0 * field[1] * uv[:, 1]
        features[t, :, 2] = (
            36.0 * field[0] * field[1] * uv[:, 0] * uv[:, 1]
        )
        features[t, :, 3] = 12.0 * (uv @ change)

        if t == length - 1:
            break

        previous_uv = uv[data["observed"][t]]
        displacement = np.sum((uv - previous_uv) ** 2, axis=1)

        observables = np.column_stack((
            uv,
            pair_features,
            displacement,
        ))

        probability = data["p"][t]
        mean = probability @ observables
        centered = observables - mean
        scale = np.sqrt(probability @ (centered * centered) + 1e-4)

        mean_uv = probability @ uv
        centered_uv = uv - mean_uv
        scale_uv = np.sqrt(
            probability @ (centered_uv * centered_uv) + 1e-4
        )

        response = (
            centered.T @ (probability[:, None] * centered_uv)
        ) / (scale[:, None] * scale_uv[None, :])

        # Ishod t+1 koristi se tek za stanje sledece predikcije.
        realized = data["observed"][t + 1]
        residual = (observables[realized] - mean) / scale

        direction = (
            response.T @ residual
        ) / (1.0 + np.sum(response * response))

        previous_field = field.copy()
        field = decay * field + (1.0 - decay) * np.tanh(direction)

    return np.ascontiguousarray(features)


@njit(parallel=True)
def local_statistics(theta, features, logp, targets, base_losses):
    """
    P(S) = P_global(S) * exp(theta.F(counts(S))) / Z_local.

    Ovo je zajednicka raspodela sedmorke.
    Lokalna log-particiona funkcija je konveksna u theta.
    """
    size = len(targets)
    losses = np.empty(size, dtype=np.float64)
    gradients = np.empty((size, 4), dtype=np.float64)

    for row in prange(size):
        count = features.shape[1]
        values = np.empty(count, dtype=np.float64)
        maximum = -np.inf

        for state in range(count):
            value = logp[row, state]
            for j in range(4):
                value += theta[j] * features[row, state, j]
            values[state] = value
            if value > maximum:
                maximum = value

        total = 0.0
        expected = np.zeros(4, dtype=np.float64)

        for state in range(count):
            weight = np.exp(values[state] - maximum)
            total += weight
            for j in range(4):
                expected[j] += weight * features[row, state, j]

        target_score = 0.0
        for j in range(4):
            target_score += theta[j] * features[row, targets[row], j]
            gradients[row, j] = (
                expected[j] / total - features[row, targets[row], j]
            )

        losses[row] = (
            base_losses[row]
            + maximum + np.log(total)
            - target_score
        )

    return losses, gradients


def objective(theta, features, logp, targets, base_losses, regularization):
    losses, gradients = local_statistics(
        theta, features, logp, targets, base_losses
    )

    value = (
        float(losses.mean())
        + 0.5 * regularization * float(theta @ theta) / 4.0
    )
    gradient = gradients.mean(axis=0) + regularization * theta / 4.0

    if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("Nefinitan lokalni cilj ili gradijent.")

    return value, gradient


def fit_local(data, features, stop, regularization):
    theta = np.zeros(4)
    last_report = [time.monotonic()]
    iterations = [0]

    args = (
        features[:stop],
        data["logp"][:stop],
        np.ascontiguousarray(data["observed"][1:stop + 1]),
        data["loss"][:stop],
        regularization,
    )

    def callback(current):
        iterations[0] += 1
        now = time.monotonic()

        if now - last_report[0] >= 30.0:
            _, gradient = objective(current, *args)
            print(
                f"Ucenje: iteracija {iterations[0]} | "
                f"gradijent: {np.max(np.abs(gradient)):.6g}",
                flush=True,
            )
            last_report[0] = now

    for attempt in range(2):
        result = minimize(
            objective,
            theta,
            args=args,
            jac=True,
            method="BFGS",
            callback=callback,
            options={"gtol": GRAD_TOL, "maxiter": MAX_ITER},
        )

        theta = np.asarray(result.x, dtype=np.float64)
        _, gradient = objective(theta, *args)
        norm = float(np.max(np.abs(gradient)))

        if norm <= GRAD_TOL:
            return theta

        if attempt == 0:
            print(
                f"Nastavak optimizacije: gradijent={norm:.6g}.",
                flush=True,
            )

    raise RuntimeError(
        f"Lokalna optimizacija nije konvergirala; gradijent={norm:.6g}."
    )


def evaluate(data, features, theta, start, stop):
    losses, _ = local_statistics(
        theta,
        features[start:stop],
        data["logp"][start:stop],
        np.ascontiguousarray(data["observed"][start + 1:stop + 1]),
        data["loss"][start:stop],
    )
    return float(losses.mean())


@njit
def best_mask(h, groups, count_bonus, lookup, k, max_run):
    """
    Tacan maksimum po broju clanova tri grupe i duzini trenutnog
    uzastopnog niza. Redosled obrade je prirodni redosled 1,...,N.
    """
    shape = (k + 1, k + 1, k + 1, max_run + 1)
    scores = np.full(shape, -np.inf)
    masks = np.zeros(shape, dtype=np.int64)
    scores[0, 0, 0, 0] = 0.0

    for number in range(len(h)):
        updated = np.full(shape, -np.inf)
        updated_masks = np.zeros(shape, dtype=np.int64)

        for c0 in range(k + 1):
            for c1 in range(k - c0 + 1):
                for c2 in range(k - c0 - c1 + 1):
                    total = c0 + c1 + c2

                    for run in range(max_run + 1):
                        old = scores[c0, c1, c2, run]
                        if not np.isfinite(old):
                            continue

                        old_mask = masks[c0, c1, c2, run]

                        # Preskocen broj prekida uzastopni niz.
                        if old > updated[c0, c1, c2, 0]:
                            updated[c0, c1, c2, 0] = old
                            updated_masks[c0, c1, c2, 0] = old_mask

                        if total == k or run == max_run:
                            continue

                        n0, n1, n2 = c0, c1, c2
                        if groups[number] == 0:
                            n0 += 1
                        elif groups[number] == 1:
                            n1 += 1
                        else:
                            n2 += 1

                        value = old + h[number]
                        if value > updated[n0, n1, n2, run + 1]:
                            updated[n0, n1, n2, run + 1] = value
                            updated_masks[n0, n1, n2, run + 1] = (
                                old_mask | (1 << number)
                            )

        scores = updated
        masks = updated_masks

    maximum = -np.inf
    result = np.int64(0)

    for c0 in range(k + 1):
        for c1 in range(k - c0 + 1):
            c2 = k - c0 - c1
            bonus = count_bonus[lookup[c0, c1]]

            for run in range(max_run + 1):
                value = scores[c0, c1, c2, run] + bonus
                if value > maximum:
                    maximum = value
                    result = masks[c0, c1, c2, run]

    return result, maximum


def qiskit_filter_check(log_weights):
    """
    Dijagonalni Krausov faktor:
        amplitude_i = exp((log_weight_i - max_log_weight)/2).

    Realizuje se unitarnim prosirenjem sa pomocnim qubitom.
    """
    count = len(log_weights)
    if count > 64:
        raise ValueError("Provera koristi jedan 6-qubitni registar.")

    initial = np.zeros(64, dtype=np.complex128)
    initial[:count] = 1.0 / np.sqrt(count)

    attenuation = np.ones(64, dtype=np.float64)
    attenuation[:count] = np.exp(
        0.5 * (log_weights - np.max(log_weights))
    )
    complement = np.sqrt(np.maximum(0.0, 1.0 - attenuation ** 2))

    dilation = np.zeros((128, 128), dtype=np.complex128)
    dilation[:64, :64] = np.diag(attenuation)
    dilation[:64, 64:] = -np.diag(complement)
    dilation[64:, :64] = np.diag(complement)
    dilation[64:, 64:] = np.diag(attenuation)

    circuit = QuantumCircuit(7)
    circuit.append(StatePreparation(initial), list(range(6)))
    circuit.unitary(dilation, list(range(7)))

    actual = Statevector.from_instruction(circuit).data[:64]
    expected = attenuation * initial

    if not np.allclose(actual, expected, atol=2e-10, rtol=2e-10):
        raise AssertionError("Qiskit provera amplitudnog faktora nije prosla.")

    actual_probability = np.abs(actual[:count]) ** 2
    actual_probability /= actual_probability.sum()

    expected_probability = np.exp(log_weights - np.max(log_weights))
    expected_probability /= expected_probability.sum()

    if not np.allclose(
        actual_probability, expected_probability, atol=2e-11
    ):
        raise AssertionError("Bornove verovatnoce nisu ispravne.")


def internal_checks():
    n = 9
    k = 3
    groups = np.array([2, 0, 1, 0, 2, 1, 0, 1, 2], dtype=np.int64)
    grid, lookup = count_grid(k)

    features = np.sin(
        np.arange(n * 2, dtype=np.float64).reshape(n, 2) * 0.23
    )
    beta = np.array([0.27, -0.19])
    h, dh, z, dz, probabilities = global_terms(
        beta, features, groups, grid, k
    )

    candidates = list(combinations(range(n), k))
    exact_z = sum(np.exp(h[list(candidate)].sum()) for candidate in candidates)

    if not np.isclose(z, exact_z, rtol=2e-12):
        raise AssertionError("Globalna normalizacija nije tacna.")
    if not np.isclose(probabilities.sum(), 1.0, atol=2e-12):
        raise AssertionError("Raspodela brojnosti nije normalizovana.")

    target = np.array([0, 3, 8], dtype=np.int64)
    base_loss = np.log(z) - h[target].sum()
    base_gradient = dz / z - dh[target].sum(axis=0)
    epsilon = 1e-5

    for j in range(2):
        plus = beta.copy()
        minus = beta.copy()
        plus[j] += epsilon
        minus[j] -= epsilon

        hp, _, zp, _, _ = global_terms(plus, features, groups, grid, k)
        hm, _, zm, _, _ = global_terms(minus, features, groups, grid, k)
        numerical = (
            np.log(zp) - hp[target].sum()
            - np.log(zm) + hm[target].sum()
        ) / (2.0 * epsilon)

        if not np.isclose(
            numerical, base_gradient[j], atol=2e-7, rtol=2e-5
        ):
            raise AssertionError("Globalni gradijent nije tacan.")

    field_features = np.sin(
        np.arange(len(grid) * 4).reshape(len(grid), 4) * 0.17
    ).astype(np.float64)
    theta = np.array([0.25, -0.18, 0.11, 0.32])

    target_counts = np.bincount(groups[target], minlength=3)
    target_index = lookup[target_counts[0], target_counts[1]]

    with np.errstate(divide="ignore"):
        logp = np.log(probabilities)[None, :]

    local_x = np.ascontiguousarray(field_features[None, :, :])
    local_target = np.array([target_index], dtype=np.int64)
    local_base = np.array([base_loss])

    losses, gradients = local_statistics(
        theta, local_x, logp, local_target, local_base
    )

    bonus = field_features @ theta
    exact_scores = []

    for candidate in candidates:
        counts = np.bincount(groups[list(candidate)], minlength=3)
        index = lookup[counts[0], counts[1]]
        exact_scores.append(h[list(candidate)].sum() + bonus[index])

    exact_logz = np.logaddexp.reduce(np.asarray(exact_scores))
    expected_loss = (
        exact_logz - h[target].sum() - bonus[target_index]
    )

    if not np.isclose(losses[0], expected_loss, atol=2e-11):
        raise AssertionError("Zajednicki NLL nije tacan.")

    for j in range(4):
        plus = theta.copy()
        minus = theta.copy()
        plus[j] += epsilon
        minus[j] -= epsilon

        lp = local_statistics(
            plus, local_x, logp, local_target, local_base
        )[0][0]
        lm = local_statistics(
            minus, local_x, logp, local_target, local_base
        )[0][0]

        if not np.isclose(
            (lp - lm) / (2.0 * epsilon),
            gradients[0, j],
            atol=2e-7,
            rtol=2e-5,
        ):
            raise AssertionError("Lokalni gradijent nije tacan.")

    _, maximum = best_mask(h, groups, bonus, lookup, k, 4)
    if not np.isclose(maximum, max(exact_scores), atol=2e-11):
        raise AssertionError("NEXT maksimum nije tacan.")

    # Ogranicenje od najvise cetiri uzastopna.
    test_grid, test_lookup = count_grid(5)
    test_bonus = 0.2 * np.sin(np.arange(len(test_grid)))
    allowed_scores = []

    for candidate in combinations(range(n), 5):
        if all(candidate[j] == candidate[0] + j for j in range(5)):
            continue
        counts = np.bincount(groups[list(candidate)], minlength=3)
        index = test_lookup[counts[0], counts[1]]
        allowed_scores.append(h[list(candidate)].sum() + test_bonus[index])

    _, maximum = best_mask(
        h, groups, test_bonus, test_lookup, 5, 4
    )
    if not np.isclose(maximum, max(allowed_scores), atol=2e-11):
        raise AssertionError("Ograniceni NEXT maksimum nije tacan.")

    # Permutacija oznaka ne menja raspodelu.
    permutation = np.array([6, 0, 8, 2, 1, 7, 4, 3, 5])
    inverse = np.argsort(permutation)
    hp, _, zp, _, pp = global_terms(
        beta,
        np.ascontiguousarray(features[permutation]),
        np.ascontiguousarray(groups[permutation]),
        grid,
        k,
    )
    if (
        not np.isclose(np.log(zp) - hp[inverse[target]].sum(), base_loss)
        or not np.allclose(pp, probabilities, atol=2e-12)
    ):
        raise AssertionError("Model zavisi od numerickih oznaka.")

    toy_draws = np.array([
        sorted((t + 5 * j) % N for j in range(K))
        for t in range(85)
    ], dtype=np.int64)
    fixed_groups = np.arange(N, dtype=np.int64) % 3

    full = global_sequence(toy_draws, fixed_groups)
    prefix = global_sequence(toy_draws[:75], fixed_groups)

    if (
        not np.array_equal(full["h"][:75], prefix["h"])
        or not np.array_equal(full["p"][:75], prefix["p"])
    ):
        raise AssertionError("Globalno ucenje narusava hronologiju.")

    full_local = local_feature_sequence(full, 12.0, warmup=20)
    prefix_local = local_feature_sequence(prefix, 12.0, warmup=20)

    if not np.array_equal(full_local[:75], prefix_local):
        raise AssertionError("Lokalno polje narusava hronologiju.")

    # Blokovi za pojedinacni registar i kolektivnu brojnost.
    qiskit_filter_check(np.linspace(-0.4, 0.4, N))
    full_grid, _ = count_grid(K)
    qiskit_filter_check(0.3 * np.sin(np.arange(len(full_grid))))


def process_csv(path):
    draws = read_csv(path)
    pair_count = len(draws) - 1
    training_end = int(0.70 * pair_count)
    validation_end = int(0.85 * pair_count)

    print()
    print(f"CSV: {path.name}", flush=True)
    print("Hronolosko ucenje globalnog modela.", flush=True)

    groups = learn_groups(draws[:WARMUP])
    data = global_sequence(draws, groups)
    candidates = []

    for half_life in HALF_LIVES:
        local_features = local_feature_sequence(data, half_life)

        for regularization in REGULARIZATIONS:
            print(
                f"Ucenje lokalnog polja: memorija={half_life:g} | "
                f"reg={regularization:g}.",
                flush=True,
            )
            try:
                theta = fit_local(
                    data, local_features, training_end, regularization
                )
                validation_nll = evaluate(
                    data, local_features, theta,
                    training_end, validation_end,
                )
                candidates.append(
                    (validation_nll, half_life, regularization)
                )
            except (RuntimeError, FloatingPointError) as exc:
                print(f"PROVERA: kandidat odbacen: {exc}", flush=True)

    if not candidates:
        raise RuntimeError("Nijedan lokalni kandidat nije prosao.")

    validation_nll, half_life, regularization = min(candidates)
    print(
        f"Validacija NLL: {validation_nll:.6f} | "
        f"memorija: {half_life:g} | reg: {regularization:g}",
        flush=True,
    )

    local_features = local_feature_sequence(data, half_life)

    print("Ucenje lokalnog modela za test.", flush=True)
    theta = fit_local(
        data, local_features, validation_end, regularization
    )
    test_nll = evaluate(
        data, local_features, theta, validation_end, pair_count
    )
    base_test_nll = float(
        data["loss"][validation_end:pair_count].mean()
    )
    print(
        f"Test NLL: {test_nll:.6f} | "
        f"globalni bez lokalnog polja: {base_test_nll:.6f}",
        flush=True,
    )

    print("Zavrsno ucenje: svi istorijski prelazi.", flush=True)
    theta = fit_local(
        data, local_features, pair_count, regularization
    )

    h = data["h"][-1]
    count_bonus = local_features[-1] @ theta

    print("NEXT: tacan maksimum dinamickim programiranjem.", flush=True)
    mask, maximum = best_mask(
        h, groups, count_bonus, data["lookup"], K, 4
    )
    _, negative_minimum = best_mask(
        -h, groups, -count_bonus, data["lookup"], K, 4
    )

    if (
        not np.isfinite(maximum)
        or maximum + negative_minimum <= 1e-10
    ):
        raise RuntimeError("Raspodela je numericki ravna; NEXT nije razluciv.")

    mask = int(mask)
    selected = np.array(
        [i for i in range(N) if mask & (1 << i)],
        dtype=np.int64,
    )

    if len(selected) != K:
        raise RuntimeError("NEXT nema sedam razlicitih brojeva.")

    result = (selected + 1).tolist()
    print(f"NEXT: {result}", flush=True)

    if np.array_equal(selected, draws[-1]):
        print("PROVERA: NEXT se poklapa sa poslednjim kolom.", flush=True)

    lower = sum(value <= 19 for value in result)
    if lower >= 6 or lower <= 1:
        print(
            "PROVERA: najmanje sest brojeva je u istoj polovini.",
            flush=True,
        )

    if DETAILS:
        print(f"Lokalni parametri: {theta.tolist()}")
        print(f"Velicine naucenih grupa: {np.bincount(groups).tolist()}")
        print(f"Raspon NEXT log-skorova: {maximum + negative_minimum:.6g}")

    return {
        "path": path,
        "draws": draws,
        "next": tuple(result),
        "h": h,
        "groups": groups,
        "bonus": count_bonus,
    }


def main():
    print("Quantum Local Residual Field V1.")
    print("Globalna dinamika i zajednicko lokalno polje odstupanja.")
    print("Sedam 6-qubitnih registara; kolektivni amplitudni faktor brojnosti.")
    print("Lokalna analiticka simulacija; Qiskit proverava amplitudne blokove.")
    print("Ucenje i dinamicko programiranje su klasicni.")
    print("Tacan NLL cele sedmorke; konveksno ucenje lokalnih parametara.")
    print("Globalni model se azurira tek posle poznatog ishoda.")
    print(f"Lokalno polje aktivira se posle pocetnih {WARMUP} kola.")
    print("NEXT: najvise cetiri uzastopna broja.")
    print("Pokretanje internih provera.", flush=True)

    try:
        internal_checks()
    except KeyboardInterrupt:
        print()
        print("Provera prekinuta korisnickim zahtevom.")
        return 130
    except Exception as exc:
        print(f"STOP: interna provera nije prosla: {exc}", flush=True)
        return 1

    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        try:
            results.append(process_csv(path))
        except KeyboardInterrupt:
            print()
            print("Obrada prekinuta korisnickim zahtevom.", flush=True)
            return 130
        except Exception as exc:
            failed = True
            print(f"STOP za ovaj CSV: {exc}", flush=True)

    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            left = results[i]
            right = results[j]

            if left["next"] != right["next"]:
                continue

            same_input = np.array_equal(left["draws"], right["draws"])
            same_groups = np.array_equal(left["groups"], right["groups"])
            global_difference = np.linalg.norm(left["h"] - right["h"])

            print()
            print(
                f"PROVERA: isti NEXT za {left['path'].name} "
                f"i {right['path'].name}.",
                flush=True,
            )
            print(
                f"Isti CSV sadrzaj: {same_input} | "
                f"iste grupe: {same_groups} | "
                f"razlika globalnih polja: {global_difference:.6g}",
                flush=True,
            )

            if same_groups:
                local_difference = np.linalg.norm(
                    left["bonus"] - right["bonus"]
                )
                print(
                    f"Razlika lokalnih polja: {local_difference:.6g}",
                    flush=True,
                )

    if failed:
        print()
        print("Obrada nije kompletna: neki CSV-ovi nisu prosli provere.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Quantum Local Residual Field V1.
Globalna dinamika i zajednicko lokalno polje odstupanja.
Sedam 6-qubitnih registara; kolektivni amplitudni faktor brojnosti.
Lokalna analiticka simulacija; Qiskit proverava amplitudne blokove.
Ucenje i dinamicko programiranje su klasicni.
Tacan NLL cele sedmorke; konveksno ucenje lokalnih parametara.
Globalni model se azurira tek posle poznatog ishoda.
Lokalno polje aktivira se posle pocetnih 64 kola.
NEXT: najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4728_k95.csv
Hronolosko ucenje globalnog modela.
Ucenje lokalnog polja: memorija=12 | reg=0.01.
Ucenje lokalnog polja: memorija=12 | reg=0.001.
Ucenje lokalnog polja: memorija=36 | reg=0.01.
Ucenje lokalnog polja: memorija=36 | reg=0.001.
Validacija NLL: 16.548429 | memorija: 12 | reg: 0.001
Ucenje lokalnog modela za test.
Test NLL: 16.549911 | globalni bez lokalnog polja: 16.549115
Zavrsno ucenje: svi istorijski prelazi.
NEXT: tacan maksimum dinamickim programiranjem.
NEXT: [6, 9, 21, 28, 30, 38, 39]

CSV: loto7_4728_k95_loto_2986.csv
Hronolosko ucenje globalnog modela.
Ucenje lokalnog polja: memorija=12 | reg=0.01.
Ucenje lokalnog polja: memorija=12 | reg=0.001.
Ucenje lokalnog polja: memorija=36 | reg=0.01.
Ucenje lokalnog polja: memorija=36 | reg=0.001.
Validacija NLL: 16.551342 | memorija: 12 | reg: 0.01
Ucenje lokalnog modela za test.
Test NLL: 16.549579 | globalni bez lokalnog polja: 16.549597
Zavrsno ucenje: svi istorijski prelazi.
NEXT: tacan maksimum dinamickim programiranjem.
NEXT: [6, 9, 14, 17, 21, 28, 38]

CSV: loto7_4728_k95_loto_plus_1742.csv
Hronolosko ucenje globalnog modela.
Ucenje lokalnog polja: memorija=12 | reg=0.01.
Ucenje lokalnog polja: memorija=12 | reg=0.001.
Ucenje lokalnog polja: memorija=36 | reg=0.01.
Ucenje lokalnog polja: memorija=36 | reg=0.001.
Validacija NLL: 16.543212 | memorija: 36 | reg: 0.001
Ucenje lokalnog modela za test.
Test NLL: 16.547863 | globalni bez lokalnog polja: 16.546692
Zavrsno ucenje: svi istorijski prelazi.
NEXT: tacan maksimum dinamickim programiranjem.
NEXT: [3, 4, 6, 24, 25, 28, 33]
"""



"""
Razdvajanje globalne dinamike od lokalnih odstupanja.

Loeb i Trivedi predlažu da se moguća neuniformnost tamne energije traži kroz više povezanih odstupanja koja mora objasniti isti model, nakon uračunavanja poznatih efekata. To je predloženi test, ne potvrđeno otkriće. 


- Model cele istorije daje osnovnu dinamiku.
- Dodatno skriveno polje uči odstupanja karakteristična za trenutno stanje.
- Isto polje mora zajedno objasniti promene pojedinačnih brojeva, njihovih parova i vremenskih zavisnosti. Tako pojedinačno odstupanje teže dobija neopravdano veliku težinu.


Ovde „lokalno” znači slična istorijska stanja, a ne susedne brojeve ili donju/gornju polovinu.

Poseban doprinos je zajedničko učenje preostalih odstupanja uz proveru njihove međusobne saglasnosti. To je moja metodološka adaptacija; kosmološke jednačine ne bih direktno prenosio na Loto.

V1 sa globalnim modelom i lokalnim rezidualnim poljem koje povezuje odstupanja pojedinačnih grupa, parova i promena kroz kola. Učenje je hronološko, a NEXT maksimum računa se tačno. 

Razdvojio sam učenje na dva dela: globalni model se ažurira tek posle poznatog ishoda, a lokalno polje dobija samo prethodno uočena odstupanja. Lokalni parametri uče se konveksnom optimizacijom. NEXT se dobija tačnim dinamičkim programiranjem, bez obilaska svih 15 miliona kombinacija.

Globalni model uči redom kroz istoriju. Lokalno polje povezuje odstupanja grupa, parova i promena između kola. Normalizacija i NEXT maksimum računaju se tačno.
"""
