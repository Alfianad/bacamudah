"""Kontrol agen, independen dari model dan antarmuka."""
import re
import time
from collections import Counter

MAX_TOKENS = 512
THRESHOLD = 0.5


class GenerationLimitError(Exception):
    """Generation stopped before completion at the token cap."""


def label(score):
    return "Sulit" if score >= THRESHOLD else "Mudah"


def numbers(text):
    """Jaga angka, termasuk pecahan desimal dan persentase."""
    return Counter(re.findall(r"\d+(?:[.,]\d+)*(?:%)?", re.sub(r"\s+%", "%", text)))


def run_agent(text, max_rounds, score_fn, generate_fn, count_fn):
    """Nilai input, panggil generator bila perlu, dan verifikasi kandidat."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Masukkan teks akademik terlebih dahulu.")
    if count_fn(text) > MAX_TOKENS:
        raise ValueError(
            f"Input melampaui {MAX_TOKENS} token WordPiece. "
            "Pisahkan teks menjadi beberapa paragraf."
        )
    if not isinstance(max_rounds, int) or not 1 <= max_rounds <= 3:
        raise ValueError("Maksimal putaran harus 1–3.")

    started = time.perf_counter()
    initial = score_fn(text)
    initial_seconds = time.perf_counter() - started
    best_text, best_score = text, initial
    trace = [{
        "putaran": 0, "label": label(initial), "skor_sulit": initial,
        "status": "Penilaian awal", "generate_s": None, "score_s": initial_seconds,
    }]
    if initial < THRESHOLD:
        return {
            "hasil": text, "awal": initial, "akhir": initial,
            "status": "Teks sudah mudah. Teks asli dipertahankan.",
            "trace": trace,
        }

    previous = ""
    source_numbers = numbers(text)
    for attempt in range(1, max_rounds + 1):
        started = time.perf_counter()
        try:
            candidate = generate_fn(text, previous, attempt).strip()
        except GenerationLimitError:
            trace.append({"putaran": attempt, "label": "—", "skor_sulit": None,
                          "status": "Ditolak: output mencapai batas token sebelum selesai",
                          "generate_s": time.perf_counter() - started, "score_s": None})
            previous = ""
            continue
        generation_seconds = time.perf_counter() - started
        if not candidate:
            reason = "Hasil kosong"
        elif count_fn(candidate) > MAX_TOKENS:
            reason = "Hasil terlalu panjang"
        elif numbers(candidate) != source_numbers:
            reason = "Angka berbeda dari sumber"
        else:
            reason = None

        if reason:
            trace.append({
                "putaran": attempt, "label": "—", "skor_sulit": None,
                "status": f"Ditolak: {reason}",
                "generate_s": generation_seconds, "score_s": None,
            })
            previous = candidate if reason != "Hasil terlalu panjang" else ""
            continue

        started = time.perf_counter()
        score = score_fn(candidate)
        scoring_seconds = time.perf_counter() - started
        improved = score < best_score
        if improved:
            best_text, best_score = candidate, score
        trace.append({
            "putaran": attempt, "label": label(score), "skor_sulit": score,
            "status": "Kandidat terbaik" if improved else "Tidak lebih baik",
            "generate_s": generation_seconds, "score_s": scoring_seconds,
        })
        previous = candidate
        if best_score < THRESHOLD:
            break

    if best_score < THRESHOLD:
        status = "Penyederhanaan berhasil menurut classifier."
    elif best_text != text:
        status = "Batas putaran tercapai. Kandidat terbaik masih tergolong sulit."
    else:
        status = "Tidak ada kandidat lebih mudah yang lolos. Teks asli dipertahankan."

    return {
        "hasil": best_text, "awal": initial, "akhir": best_score,
        "status": status, "trace": trace,
    }
