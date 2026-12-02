import numpy as np

from .features import create_feature_matrix, extract_seismic_attributes


def split_trace_groups(groups, train_fraction=0.64, tuning_fraction=0.16):
    """Return contiguous trace splits with no group crossing a boundary."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or not 0 < train_fraction < train_fraction + tuning_fraction < 1:
        raise ValueError("Grupos ou proporções de divisão inválidos.")
    _, first, last_group = np.unique(groups, return_index=True, return_inverse=True)
    last = np.zeros(len(first), dtype=int)
    np.maximum.at(last, last_group, np.arange(len(groups)))
    boundary = np.flatnonzero(
        np.maximum.accumulate(last[last_group]) == np.arange(len(groups))
    )[:-1] + 1
    if len(boundary) < 2:
        raise ValueError("São necessários três blocos contíguos sem CDPs compartilhados.")
    first_cut = np.argmin(abs(boundary[:-1] - len(groups) * train_fraction))
    second_cut = first_cut + 1 + np.argmin(
        abs(boundary[first_cut + 1:] - len(groups) * (train_fraction + tuning_fraction))
    )
    return np.split(np.arange(len(groups)), [boundary[first_cut], boundary[second_cut]])


def valid_signal_mask(data, mask_margins=True):
    """Keep the live interval of each trace, including interior zero crossings."""
    traces = np.asarray(data)
    if traces.ndim != 3 or traces.shape[1] != 1 or traces.shape[2] < 2:
        raise ValueError("Formato esperado: (n_traces, 1, n_samples), com n_samples >= 2.")
    if not np.isfinite(traces).all():
        raise ValueError("Traços com valores inválidos.")
    if not mask_margins:
        return np.ones(traces.shape, dtype=bool)
    live = traces != 0
    start = live.argmax(axis=2, keepdims=True)
    stop = traces.shape[2] - live[..., ::-1].argmax(axis=2, keepdims=True)
    samples = np.arange(traces.shape[2])
    return live.any(axis=2, keepdims=True) & (samples >= start) & (samples < stop)


def _feature_block(block, dt_ms, feature_names, mask_margins=True):
    valid = valid_signal_mask(block, mask_margins).ravel()
    features = extract_seismic_attributes(
        block, dt_ms, normalize=True, selected_features=feature_names
    )
    matrix = create_feature_matrix(features, feature_names)
    valid &= (features["Envelope"].ravel() > 0) & np.isfinite(matrix).all(axis=1)
    return matrix, valid


def build_sample(data, trace_indices, dt_ms, max_samples, *, feature_names,
                 seed=42, trace_batch_size=128, time_mask=None, mask_margins=True):
    """Uniformly sample eligible trace/time positions without replacement."""
    trace_indices = np.asarray(trace_indices)
    if (trace_indices.ndim != 1 or len(trace_indices) == 0
            or not np.issubdtype(trace_indices.dtype, np.integer)
            or np.any(trace_indices < 0) or np.any(trace_indices >= len(data))
            or len(np.unique(trace_indices)) != len(trace_indices)
            or max_samples <= 0 or trace_batch_size <= 0):
        raise ValueError("Índices de traços ou parâmetros de amostragem inválidos.")

    valid = valid_signal_mask(data[trace_indices], mask_margins)
    if time_mask is not None:
        time_mask = np.asarray(time_mask, dtype=bool)
        if time_mask.shape != (data.shape[2],):
            raise ValueError("A máscara temporal deve ter uma posição por amostra.")
        valid &= time_mask

    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        raise ValueError("Nenhuma amostra no intervalo válido.")
    # Draw spare positions for the uncommon case of zero analytic envelope
    # inside the live interval. Take the requested count in random draw order.
    positions = rng.choice(candidates, size=min(2 * max_samples, len(candidates)), replace=False)
    rows, times = np.divmod(positions, data.shape[2])
    sampled = np.empty((len(positions), len(feature_names)), dtype=np.float32)
    usable = np.zeros(len(positions), dtype=bool)
    for start in range(0, len(trace_indices), trace_batch_size):
        stop = start + trace_batch_size
        selected = (rows >= start) & (rows < stop)
        if selected.any():
            block = data[trace_indices[start:stop]]
            matrix, eligible = _feature_block(block, dt_ms, feature_names, mask_margins)
            indices = (rows[selected] - start) * data.shape[2] + times[selected]
            sampled[selected] = matrix[indices]
            usable[selected] = eligible[indices]

    if not usable.any():
        raise ValueError("Nenhuma amostra com atributos válidos.")
    return sampled[usable][:max_samples]


def segment_seismic_data(data, dt_ms, model, preprocessor, feature_names,
                         *, trace_batch_size=128, mask_margins=True):
    """Predict the section in trace batches, with -1 for masked positions."""
    if trace_batch_size <= 0:
        raise ValueError("O tamanho do bloco deve ser positivo.")
    segmentation = np.full(data.shape, -1, dtype=np.int16)
    for start in range(0, len(data), trace_batch_size):
        stop = start + trace_batch_size
        matrix, valid = _feature_block(data[start:stop], dt_ms, feature_names, mask_margins)
        if valid.any():
            segmentation[start:stop].reshape(-1)[valid] = model.predict(
                preprocessor.transform(matrix[valid])
            )
    return segmentation
