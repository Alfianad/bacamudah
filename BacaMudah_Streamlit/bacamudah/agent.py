"""Kontrol agen, independen dari model dan antarmuka."""
import math
import re
import time
from collections import Counter

from .lexical import simplify_lexical, structure

MAX_TOKENS = 512
THRESHOLD = 0.5


class GenerationLimitError(Exception):
    """Generation stopped before completion at the token cap."""


def label(score):
    return "Sulit" if score >= THRESHOLD else "Mudah"


def numbers(text):
    """Jaga angka, termasuk pecahan desimal dan persentase."""
    return Counter(re.findall(r"\d+(?:[.,]\d+)*(?:%)?", re.sub(r"\s+%", "%", text)))


def _acronyms(text):
    return set(re.findall(r"\b[A-Z]{2,}[A-Z0-9]*\b", text))


def _negated(text):
    return bool(re.search(r"\b(?:tidak|bukan|belum|tanpa|jangan|tak)\b", text, re.I))


def _normalized(text):
    return " ".join(text.casefold().split())


def _checked_score(score_fn, text):
    score = float(score_fn(text))
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Skor IndoBERT tidak valid.")
    return score


def run_agent(text, max_rounds, score_fn, generate_fn, count_fn):
    """Rule candidate, adaptive Qwen refinement, and unchanged IndoBERT verification."""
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
    initial = _checked_score(score_fn, text)
    initial_seconds = time.perf_counter() - started
    best_text, best_score, best_method = text, initial, "Sumber"
    source_structure = structure(text)
    trace = [{
        "putaran": 0, "metode": "Sumber", "label": label(initial), "skor_sulit": initial,
        "status": "Penilaian awal", "candidate": text, "generate_s": None, "score_s": initial_seconds,
    }]
    seen = {_normalized(text)}
    attempts = 0

    def result(status):
        return {
            "hasil": best_text, "awal": initial, "akhir": best_score,
            "metode": best_method, "status": status, "trace": trace,
            "putaran_qwen": attempts, "struktur_awal": source_structure,
            "struktur_akhir": structure(best_text),
        }

    if initial < THRESHOLD:
        return result("Teks sudah mudah menurut IndoBERT. Teks asli dipertahankan.")

    def reject(reason, method, attempt, elapsed, candidate=None):
        trace.append({
            "putaran": attempt, "metode": method, "label": "—", "skor_sulit": None,
            "status": f"Ditolak: {reason}", "candidate": candidate, "generate_s": elapsed, "score_s": None,
        })

    def consider(candidate, method, attempt, elapsed):
        nonlocal best_text, best_score, best_method
        candidate = candidate.strip()
        candidate_structure = structure(candidate)
        if not candidate:
            reason = "Hasil kosong"
        elif _normalized(candidate) in seen:
            reason = "Tidak ada perubahan / kandidat duplikat"
        elif count_fn(candidate) > MAX_TOKENS:
            reason = "Hasil terlalu panjang"
        elif numbers(candidate) != numbers(text):
            reason = "Angka berbeda dari sumber"
        elif not _acronyms(text).issubset(_acronyms(candidate)):
            reason = "Singkatan sumber hilang"
        elif _negated(text) and not _negated(candidate):
            reason = "Penanda negasi sumber hilang"
        elif source_structure["words"] >= 8 and candidate_structure["words"] < source_structure["words"] * .5:
            reason = "Hasil terlalu ringkas; berisiko menghapus fakta"
        else:
            reason = None
        if reason:
            reject(reason, method, attempt, elapsed, candidate)
            return False

        seen.add(_normalized(candidate))
        started = time.perf_counter()
        score = _checked_score(score_fn, candidate)
        elapsed_score = time.perf_counter() - started
        current = structure(best_text)
        # Unchanged classifier threshold; objective structure is only a strict tie-breaker.
        simplified_tie = (score == best_score
                          and candidate_structure["formal_terms"] < current["formal_terms"]
                          and candidate_structure["words_per_sentence"] <= current["words_per_sentence"])
        improved = score < best_score or simplified_tie
        if improved:
            best_text, best_score, best_method = candidate, score, method
        trace.append({
            "putaran": attempt, "metode": method, "label": label(score), "skor_sulit": score,
            "status": "Terbaik sementara" if improved else "Tidak lebih baik", "candidate": candidate,
            "generate_s": elapsed, "score_s": elapsed_score,
        })
        return True

    started = time.perf_counter()
    lexical = simplify_lexical(text)
    if _normalized(lexical) != _normalized(text):
        consider(lexical, "Aturan kosakata", 0, time.perf_counter() - started)

    # If lexical simplification already passes, avoid loading Qwen entirely.
    for attempt in range(1, max_rounds + 1):
        if best_score < THRESHOLD:
            break
        attempts += 1
        started = time.perf_counter()
        try:
            # Feedback always uses the best accepted text, never a rejected/worse candidate.
            candidate = generate_fn(text, best_text if best_text != text else "", attempt)
        except GenerationLimitError:
            reject("Output mencapai batas token sebelum selesai", "Qwen", attempt,
                   time.perf_counter() - started)
            continue
        consider(candidate, "Qwen", attempt, time.perf_counter() - started)

    if best_score < THRESHOLD:
        status = "Penyederhanaan berhasil menurut classifier IndoBERT."
    elif best_text != text:
        status = "Teks lebih baik menurut evaluasi agen, tetapi IndoBERT masih menilainya sulit. Makna perlu diperiksa."
    else:
        status = "Belum ada penyederhanaan yang lolos dan lebih baik. Teks asli dipertahankan."
    return result(status)
