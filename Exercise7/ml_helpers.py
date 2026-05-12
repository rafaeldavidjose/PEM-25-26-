"""
ml_helpers.py — Data Generation & ML Helpers for Physiological ML Exercise
==========================================================================
Aula 9 – Machine Learning for Physiological Signal Classification

Provides:
    - Synthetic dataset generation (horror game playtest scenario)
    - Feature extraction utilities
    - Data preparation helpers

The synthetic data mirrors the scenario from Aula 8:
    - 12 players, ~15 min horror game sessions
    - 2 jump scares per session + a "dark zone" midway
    - Modalities: EDA (4 Hz), ECG (100 Hz), Face AUs (30 Hz)

Usage:
    from ml_helpers import generate_dataset, extract_player_features
"""

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal


# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
DURATION_S = 900  # 15 minutes
EDA_FS = 4        # Hz
ECG_FS = 100      # Hz
FACE_FS = 30      # Hz

# 7 Action Units from Aula 8
AU_NAMES = ["AU01", "AU02", "AU04", "AU05", "AU12", "AU20", "AU25"]

# Scare-related AUs (brow raise, eye widen, lip part) vs calm AUs (smile)
SCARE_AUS = ["AU01", "AU02", "AU05", "AU20", "AU25"]
CALM_AUS = ["AU12"]
MIXED_AUS = ["AU04"]  # concentration / worry — fires in both contexts

FEATURE_NAMES = [
    # EDA features (6)
    "eda_mean_tonic",
    "eda_std_tonic",
    "eda_mean_phasic",
    "eda_num_peaks",
    "eda_peak_amplitude",
    "eda_auc_phasic",
    # ECG features (4)
    "ecg_mean_hr",
    "ecg_std_hr",
    "ecg_mean_hrv",
    "ecg_rmssd",
    # Face AU features (9)
    "face_mean_scare_aus",
    "face_max_scare_aus",
    "face_std_scare_aus",
    "face_mean_calm_aus",
    "face_mean_au04",
    "face_au_activation_ratio",
    "face_mean_confidence",
    "face_num_low_confidence",
    "face_au25_peak",
]

N_FEATURES = len(FEATURE_NAMES)


# ──────────────────────────────────────────────────────────────────────
# Player Archetypes (controls individual differences)
# ──────────────────────────────────────────────────────────────────────
def _make_player_profiles(n_players, rng):
    """
    Create player profiles with varying reactivity levels.
    Some players are highly reactive, some are moderate, and 1-2 are
    deliberately "stoic" — low EDA/ECG response but may still show
    facial reactions (or vice versa).
    """
    profiles = []
    for i in range(n_players):
        if i < 3:
            # Stoic players: low reactivity across ALL modalities + more noise
            # These players are genuinely hard to classify.
            profile = {
                "id": f"P{i + 1:02d}",
                "eda_reactivity": rng.uniform(0.08, 0.25),
                "ecg_reactivity": rng.uniform(0.08, 0.25),
                "face_reactivity": rng.uniform(0.10, 0.30),
                "baseline_hr": rng.uniform(58, 68),
                "baseline_eda": rng.uniform(0.5, 2.0),
                "noise_level": rng.uniform(0.12, 0.20),
            }
        elif i < 6:
            # Highly reactive players
            profile = {
                "id": f"P{i + 1:02d}",
                "eda_reactivity": rng.uniform(0.75, 1.0),
                "ecg_reactivity": rng.uniform(0.7, 0.95),
                "face_reactivity": rng.uniform(0.7, 1.0),
                "baseline_hr": rng.uniform(70, 85),
                "baseline_eda": rng.uniform(3.0, 7.0),
                "noise_level": rng.uniform(0.03, 0.08),
            }
        else:
            # Moderate players (majority)
            profile = {
                "id": f"P{i + 1:02d}",
                "eda_reactivity": rng.uniform(0.4, 0.70),
                "ecg_reactivity": rng.uniform(0.35, 0.65),
                "face_reactivity": rng.uniform(0.35, 0.70),
                "baseline_hr": rng.uniform(65, 80),
                "baseline_eda": rng.uniform(2.0, 5.0),
                "noise_level": rng.uniform(0.06, 0.14),
            }
        profiles.append(profile)

    # Shuffle so stoic players aren't always first
    rng.shuffle(profiles)
    # Re-assign IDs after shuffle
    for i, p in enumerate(profiles):
        p["id"] = f"P{i + 1:02d}"

    return profiles


# ──────────────────────────────────────────────────────────────────────
# Event Timeline Generation
# ──────────────────────────────────────────────────────────────────────
def _generate_events(n_players, rng):
    """
    Generate per-player event timelines.
    Events vary slightly across players (gameplay is not synchronized).

    Returns dict: player_id -> {
        "scare_1": time_s,
        "scare_2": time_s,
        "dark_zone_start": time_s,
        "dark_zone_end": time_s,
    }
    """
    events = {}
    for i in range(n_players):
        pid = f"P{i + 1:02d}"
        # Scare 1: around 3-4 minutes in
        s1 = rng.uniform(170, 250)
        # Scare 2: around 10-12 minutes in
        s2 = rng.uniform(580, 720)
        # Dark zone: starts around 6-7 min, lasts ~3-4 min
        dz_start = rng.uniform(350, 420)
        dz_end = dz_start + rng.uniform(180, 240)

        events[pid] = {
            "scare_1": s1,
            "scare_2": s2,
            "dark_zone_start": dz_start,
            "dark_zone_end": min(dz_end, DURATION_S - 30),
        }
    return events


# ──────────────────────────────────────────────────────────────────────
# Signal Generators
# ──────────────────────────────────────────────────────────────────────
def _scr_waveform(t, onset, amp, tau_rise=0.75, tau_decay=3.5):
    """
    Asymmetric Skin Conductance Response (SCR) waveform.
    Models the characteristic fast rise (~1-2s to peak) and slow
    exponential decay (~3-6s) of real phasic EDA responses, based on
    the Bateman function used in tools like Ledalab and cvxEDA.
    """
    dt = t - onset
    response = np.zeros_like(t)
    mask = dt > 0
    response[mask] = amp * (
        np.exp(-dt[mask] / tau_decay) - np.exp(-dt[mask] / tau_rise)
    )
    # Normalise so actual peak equals the requested amplitude
    peak_time = (tau_rise * tau_decay / (tau_decay - tau_rise)) * np.log(tau_decay / tau_rise)
    peak_val = np.exp(-peak_time / tau_decay) - np.exp(-peak_time / tau_rise)
    if peak_val > 1e-9:
        response = response / peak_val * amp
    return np.maximum(response, 0)


def _sigmoid_ramp(t, t_start, t_end, ramp_seconds=30):
    """
    Smooth sigmoid transition that ramps up at t_start and back down
    at t_end over approximately ramp_seconds. Avoids unrealistic
    step-function artifacts at zone boundaries.
    """
    k = 5.0 / ramp_seconds
    ramp_in = 1.0 / (1.0 + np.exp(-k * (t - t_start)))
    ramp_out = 1.0 / (1.0 + np.exp(k * (t - t_end)))
    return ramp_in * ramp_out


def _generate_eda(profile, events, rng):
    """Generate synthetic EDA signal at 4 Hz with realistic SCR shape."""
    n_samples = DURATION_S * EDA_FS
    t = np.linspace(0, DURATION_S, n_samples)

    # Tonic component: slow drift
    tonic = profile["baseline_eda"] + 0.5 * np.sin(2 * np.pi * t / 600)

    # Dark zone: gradual tonic increase (anticipatory tension)
    # Uses sigmoid ramp for smooth ~30s transitions at boundaries
    ev = events[profile["id"]]
    dark_ramp = _sigmoid_ramp(t, ev["dark_zone_start"], ev["dark_zone_end"], ramp_seconds=30)
    tonic += 1.2 * profile["eda_reactivity"] * dark_ramp

    # Phasic component: event-driven SCRs with asymmetric shape
    # Real SCR: fast rise (~1-2s), slow exponential decay (~3-6s)
    phasic = np.zeros(n_samples)
    react = profile["eda_reactivity"]

    for scare_key in ["scare_1", "scare_2"]:
        scare_t = ev[scare_key]
        lag = rng.uniform(1.0, 3.0)
        onset = scare_t + lag
        # Realistic SCR amplitude: 0.5-2.0 uS for strong stimuli
        amp = rng.uniform(1.0, 3.0) * react
        tau_rise = rng.uniform(0.5, 1.0)
        tau_decay = rng.uniform(3.0, 5.0)
        phasic += _scr_waveform(t, onset, amp, tau_rise, tau_decay)

    # Spontaneous phasic fluctuations (NS-SCRs, ~1-3 per minute)
    # More frequent and occasionally larger to create realistic noise floor
    n_spontaneous = rng.integers(15, 35)
    for _ in range(n_spontaneous):
        sp_t = rng.uniform(20, DURATION_S - 20)
        sp_amp = rng.uniform(0.2, 1.2) * react * 0.5
        tau_r = rng.uniform(0.5, 1.0)
        tau_d = rng.uniform(2.5, 4.5)
        phasic += _scr_waveform(t, sp_t, sp_amp, tau_r, tau_d)

    raw = tonic + phasic + rng.normal(0, profile["noise_level"] * 0.5, n_samples)
    raw = np.maximum(raw, 0.1)  # EDA can't be negative

    return pd.DataFrame({"time": t, "eda_raw": raw, "eda_tonic": tonic, "eda_phasic": phasic})


def _generate_ecg_features(profile, events, rng):
    """
    Generate synthetic heart-rate and HRV time series at 1 Hz
    (pre-extracted from raw ECG, which avoids students needing to do
    R-peak detection again — they did that in Aula 8).
    """
    t = np.arange(0, DURATION_S, 1.0)  # 1 Hz
    n = len(t)
    ev = events[profile["id"]]
    react = profile["ecg_reactivity"]
    base_hr = profile["baseline_hr"]

    # Baseline HR with slow respiratory sinus arrhythmia
    hr = base_hr + 2.0 * np.sin(2 * np.pi * t / 4.0)  # ~0.25 Hz breathing

    # Dark zone: gradual HR increase (anticipatory anxiety)
    for i in range(n):
        if ev["dark_zone_start"] <= t[i] <= ev["dark_zone_end"]:
            progress = (t[i] - ev["dark_zone_start"]) / (ev["dark_zone_end"] - ev["dark_zone_start"])
            hr[i] += 8.0 * react * progress

    # Scare responses: sharp HR spike then recovery
    for scare_key in ["scare_1", "scare_2"]:
        scare_t = ev[scare_key]
        spike_amp = rng.uniform(12, 25) * react
        for i in range(n):
            dt = t[i] - scare_t
            if 0 < dt < 20:
                # Fast rise, slower decay
                if dt < 3:
                    hr[i] += spike_amp * (dt / 3.0)
                else:
                    hr[i] += spike_amp * np.exp(-(dt - 3) / 8.0)

    hr += rng.normal(0, 1.5, n)
    hr = np.clip(hr, 50, 150)

    # HRV: inverse relationship with stress
    # Higher HR → lower HRV (less variability = more stress)
    base_hrv = rng.uniform(40, 70)
    hrv = base_hrv - 0.3 * (hr - base_hr) + rng.normal(0, 5, n)
    hrv = np.clip(hrv, 10, 120)

    # IBI (inter-beat interval) in ms
    ibi = 60000.0 / hr

    return pd.DataFrame({"time": t, "heart_rate": hr, "hrv_ms": hrv, "ibi_ms": ibi})


def _generate_face_aus(profile, events, rng):
    """Generate synthetic Face AU intensities at 30 Hz."""
    n_samples = DURATION_S * FACE_FS
    t = np.linspace(0, DURATION_S, n_samples)
    ev = events[profile["id"]]
    react = profile["face_reactivity"]

    data = {"time": t}

    # Pre-compute sigmoid ramp for dark zone (used by AU04)
    dark_ramp = _sigmoid_ramp(t, ev["dark_zone_start"], ev["dark_zone_end"], ramp_seconds=20)

    for au in AU_NAMES:
        baseline = rng.uniform(0.02, 0.15)
        signal = np.full(n_samples, baseline)

        if au in SCARE_AUS:
            # Spike at scares
            for scare_key in ["scare_1", "scare_2"]:
                scare_t = ev[scare_key]
                lag = rng.uniform(0.1, 0.8)  # Face is fast
                amp = rng.uniform(1.5, 4.0) * react
                width = rng.uniform(1.0, 3.0)
                signal += amp * np.exp(-0.5 * ((t - (scare_t + lag)) / width) ** 2)

            # AU25 (lip part) is especially reactive
            if au == "AU25":
                signal *= 1.3

        elif au in CALM_AUS:
            # AU12 (smile): higher during calm, dips during scares
            signal += 0.5 * react
            for scare_key in ["scare_1", "scare_2"]:
                scare_t = ev[scare_key]
                signal -= 0.4 * react * np.exp(-0.5 * ((t - scare_t) / 3.0) ** 2)

            # Some nervous laughter after scares
            for scare_key in ["scare_1", "scare_2"]:
                scare_t = ev[scare_key]
                laugh_t = scare_t + rng.uniform(5, 10)
                signal += 0.6 * react * np.exp(-0.5 * ((t - laugh_t) / 2.0) ** 2)

        elif au in MIXED_AUS:
            # AU04 (brow lowerer): fires during concentration and fear
            # Elevated during dark zone — uses smooth sigmoid ramp
            signal += 0.8 * react * dark_ramp
            # Also spikes at scares
            for scare_key in ["scare_1", "scare_2"]:
                scare_t = ev[scare_key]
                signal += 1.0 * react * np.exp(-0.5 * ((t - scare_t) / 2.0) ** 2)

        # Add noise and clamp
        signal += rng.normal(0, 0.08, n_samples)
        signal = np.clip(signal, 0, 5)
        data[au] = signal

    # Confidence score: generally high but drops occasionally
    confidence = np.ones(n_samples) * 0.92
    # Random drops (player looks away, covers face, etc.)
    n_drops = rng.integers(5, 15)
    for _ in range(n_drops):
        drop_t = rng.uniform(10, DURATION_S - 10)
        drop_dur = rng.uniform(1, 5)
        drop_mask = (t >= drop_t) & (t <= drop_t + drop_dur)
        confidence[drop_mask] = rng.uniform(0.1, 0.5)

    # During scares, some players cover face → confidence drops
    for scare_key in ["scare_1", "scare_2"]:
        if rng.random() < 0.3:  # 30% chance
            scare_t = ev[scare_key]
            cover_mask = (t >= scare_t) & (t <= scare_t + rng.uniform(1, 3))
            confidence[cover_mask] = rng.uniform(0.15, 0.4)

    confidence += rng.normal(0, 0.03, n_samples)
    confidence = np.clip(confidence, 0, 1)
    data["confidence"] = confidence

    return pd.DataFrame(data)


# ──────────────────────────────────────────────────────────────────────
# Feature Extraction
# ──────────────────────────────────────────────────────────────────────
def extract_window_features(eda_df, ecg_df, face_df, t_start, t_end, confidence_threshold=0.6):
    """
    Extract a feature vector from one time window across all modalities.

    Parameters
    ----------
    eda_df : pd.DataFrame
        EDA data with columns: time, eda_raw, eda_tonic, eda_phasic
    ecg_df : pd.DataFrame
        ECG-derived data with columns: time, heart_rate, hrv_ms, ibi_ms
    face_df : pd.DataFrame
        Face AU data with columns: time, AU01..AU25, confidence
    t_start, t_end : float
        Window boundaries in seconds.
    confidence_threshold : float
        Minimum face confidence to include a frame.

    Returns
    -------
    features : np.ndarray of shape (N_FEATURES,)
        Extracted feature vector.
    """
    # ── EDA features ──
    eda_win = eda_df[(eda_df["time"] >= t_start) & (eda_df["time"] < t_end)]
    if len(eda_win) < 2:
        eda_feats = np.zeros(6)
    else:
        tonic = eda_win["eda_tonic"].values
        phasic = eda_win["eda_phasic"].values

        # Peak detection on phasic
        peaks, properties = scipy_signal.find_peaks(phasic, height=0.1, distance=EDA_FS)
        peak_heights = properties["peak_heights"] if len(peaks) > 0 else np.array([0.0])

        eda_feats = np.array([
            np.mean(tonic),                          # mean tonic level
            np.std(tonic),                           # tonic variability
            np.mean(phasic),                         # mean phasic activity
            len(peaks),                              # number of phasic peaks
            np.mean(peak_heights) if len(peaks) > 0 else 0.0,  # mean peak amplitude
            np.trapezoid(np.maximum(phasic, 0)) / EDA_FS,       # AUC of phasic
        ])

    # ── ECG features ──
    ecg_win = ecg_df[(ecg_df["time"] >= t_start) & (ecg_df["time"] < t_end)]
    if len(ecg_win) < 2:
        ecg_feats = np.zeros(4)
    else:
        hr = ecg_win["heart_rate"].values
        ibi = ecg_win["ibi_ms"].values
        successive_diff = np.diff(ibi)

        ecg_feats = np.array([
            np.mean(hr),                                          # mean heart rate
            np.std(hr),                                           # HR variability
            np.mean(ecg_win["hrv_ms"].values),                    # mean HRV
            np.sqrt(np.mean(successive_diff ** 2)) if len(successive_diff) > 0 else 0.0,  # RMSSD
        ])

    # ── Face AU features ──
    face_win = face_df[(face_df["time"] >= t_start) & (face_df["time"] < t_end)]
    if len(face_win) < 2:
        face_feats = np.zeros(9)
    else:
        conf = face_win["confidence"].values
        good_mask = conf >= confidence_threshold
        n_good = good_mask.sum()

        if n_good < 2:
            face_feats = np.zeros(9)
        else:
            good_frames = face_win[good_mask]

            scare_au_vals = good_frames[SCARE_AUS].values
            calm_au_vals = good_frames[CALM_AUS].values
            au04_vals = good_frames["AU04"].values

            # Mean intensity of scare-related AUs
            mean_scare = np.mean(scare_au_vals)
            max_scare = np.max(scare_au_vals)
            std_scare = np.std(scare_au_vals)

            # Mean calm AU (smile)
            mean_calm = np.mean(calm_au_vals)

            # AU04 mean (concentration/worry)
            mean_au04 = np.mean(au04_vals)

            # Activation ratio: scare AUs vs calm AUs
            ratio = mean_scare / (mean_calm + 1e-6)

            # Confidence stats
            mean_conf = np.mean(conf)
            n_low_conf = (~good_mask).sum()

            # AU25 peak (lip part — most reactive to startle)
            au25_peak = good_frames["AU25"].max()

            face_feats = np.array([
                mean_scare, max_scare, std_scare,
                mean_calm, mean_au04, ratio,
                mean_conf, n_low_conf, au25_peak,
            ])

    return np.concatenate([eda_feats, ecg_feats, face_feats])


def build_feature_matrix(player_data, events, window_size=10, step_size=5,
                         scare_response_window=15, confidence_threshold=0.6):
    """
    Build a complete feature matrix and label vector from all players.

    Parameters
    ----------
    player_data : dict
        player_id -> {"eda": DataFrame, "ecg": DataFrame, "face": DataFrame}
    events : dict
        player_id -> {"scare_1": float, "scare_2": float, ...}
    window_size : int
        Window duration in seconds.
    step_size : int
        Step between consecutive windows in seconds.
    scare_response_window : float
        Duration (in seconds) after a scare event during which a window
        is labelled as a "scare" window.
    confidence_threshold : float
        Minimum face tracking confidence.

    Returns
    -------
    X : np.ndarray of shape (n_windows, N_FEATURES)
    y : np.ndarray of shape (n_windows,)  — binary labels (0 or 1)
    player_ids : list — which player each row belongs to
    window_times : list of tuples — (t_start, t_end) for each row
    """
    all_X = []
    all_y = []
    all_pids = []
    all_times = []

    for pid, data in player_data.items():
        ev = events[pid]
        scare_times = [ev["scare_1"], ev["scare_2"]]

        t_start = 0
        while t_start + window_size <= DURATION_S:
            t_end = t_start + window_size

            # Extract features
            feats = extract_window_features(
                data["eda"], data["ecg"], data["face"],
                t_start, t_end, confidence_threshold
            )

            # Label: 1 if window overlaps with scare response period
            label = 0
            for st in scare_times:
                scare_start = st
                scare_end = st + scare_response_window
                if t_start < scare_end and t_end > scare_start:
                    label = 1
                    break

            all_X.append(feats)
            all_y.append(label)
            all_pids.append(pid)
            all_times.append((t_start, t_end))

            t_start += step_size

    X = np.array(all_X)
    y = np.array(all_y)

    return X, y, all_pids, all_times


# ──────────────────────────────────────────────────────────────────────
# Dataset Generation (Main Entry Point)
# ──────────────────────────────────────────────────────────────────────
def generate_dataset(n_players=12, seed=42):
    """
    Generate the complete synthetic dataset for the ML exercise.

    Parameters
    ----------
    n_players : int
        Number of simulated players.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    player_data : dict
        player_id -> {"eda": DataFrame, "ecg": DataFrame, "face": DataFrame}
    events : dict
        player_id -> {"scare_1": float, "scare_2": float,
                       "dark_zone_start": float, "dark_zone_end": float}
    profiles : list of dict
        Player profiles with reactivity parameters.
    """
    rng = np.random.default_rng(seed)
    profiles = _make_player_profiles(n_players, rng)
    events = _generate_events(n_players, rng)

    player_data = {}
    for prof in profiles:
        pid = prof["id"]
        eda = _generate_eda(prof, events, rng)
        ecg = _generate_ecg_features(prof, events, rng)
        face = _generate_face_aus(prof, events, rng)
        player_data[pid] = {"eda": eda, "ecg": ecg, "face": face}

    return player_data, events, profiles


def get_player_summary(profiles):
    """
    Return a DataFrame summarizing player profiles (useful for inspection).
    """
    rows = []
    for p in profiles:
        rows.append({
            "Player": p["id"],
            "EDA Reactivity": f"{p['eda_reactivity']:.2f}",
            "ECG Reactivity": f"{p['ecg_reactivity']:.2f}",
            "Face Reactivity": f"{p['face_reactivity']:.2f}",
            "Baseline HR": f"{p['baseline_hr']:.0f} bpm",
            "Baseline EDA": f"{p['baseline_eda']:.1f} µS",
            "Archetype": (
                "Stoic" if p["eda_reactivity"] < 0.35 and p["ecg_reactivity"] < 0.35
                else "Reactive" if p["eda_reactivity"] > 0.75
                else "Moderate"
            ),
        })
    return pd.DataFrame(rows)
