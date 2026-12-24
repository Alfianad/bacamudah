"""Conservative Indonesian lexical simplification; deterministic and model-free."""
import re

# Phrase-first; only replacements that are generally safe in academic prose.
# Technical names, statistical terms and numerical values are not translated.
REPLACEMENTS = {
    "melakukan pengamatan": "mengamati",
    "melakukan pengukuran": "mengukur",
    "melakukan pemeriksaan": "memeriksa",
    "melakukan pengujian": "menguji",
    "melakukan perbandingan": "membandingkan",
    "melakukan pencatatan": "mencatat",
    "melakukan pengumpulan data": "mengumpulkan data",
    "melakukan evaluasi": "menilai",
    "dalam rangka": "untuk",
    "pada saat": "ketika",
    "dengan demikian": "jadi",
    "oleh karena itu": "karena itu",
    "proses pembelajaran": "proses belajar",
    "sektor pendidikan": "bidang pendidikan",
    "memiliki tujuan untuk": "bertujuan untuk",
    "implementasi": "penerapan",
    "mengimplementasikan": "menerapkan",
    "diimplementasikan": "diterapkan",
    "implementasi program": "pelaksanaan program",
    "mengindikasikan": "menunjukkan",
    "mengidentifikasi": "mengenali",
    "diperoleh": "didapat",
    "memerlukan": "membutuhkan",
    "merupakan": "adalah",
    "dikarenakan": "karena",
    "sehubungan dengan": "terkait",
    "berkenaan dengan": "terkait",
    "mengenai": "tentang",
    "apabila": "jika",
    "bilamana": "jika",
    "kendati": "meskipun",
    "perihal": "tentang",
    "senantiasa": "selalu",
    "namun demikian": "namun",
    "selanjutnya": "kemudian",
    "ditinjau dari": "dilihat dari",
    "mengeliminasi": "menghilangkan",
    "redundansi": "pengulangan yang tidak perlu",
    "meminimalkan": "menekan serendah mungkin",
    "menyebabkan terjadinya": "menyebabkan",
    "konsekuensi": "akibat",
}
_PATTERN = re.compile(
    r"(?<![\w-])(?:" + "|".join(re.escape(x) for x in sorted(REPLACEMENTS, key=len, reverse=True)) + r")(?![\w-])",
    re.IGNORECASE,
)
_PROTECTED = re.compile(r'("[^"\n]*"|“[^”\n]*”|`[^`\n]*`|https?://[^\s]+)')
_WORD = re.compile(r"\b[\w]+(?:-[\w]+)*\b", re.UNICODE)


def simplify_lexical(text):
    """Keep quotes, links, code, uppercase acronyms and original formatting."""
    def replace(match):
        value = match.group()
        if value.isupper() or (not value.islower() and not value[0].isupper()):
            return value
        # Title case in the middle of prose may be a proper name; skip it.
        if value[0].isupper():
            preceding = match.string[:match.start()].rstrip()
            if preceding and preceding[-1] not in ".!?;:":
                return value
        replacement = REPLACEMENTS[value.lower()]
        return replacement[:1].upper() + replacement[1:] if value[0].isupper() else replacement

    return "".join(s if i % 2 else _PATTERN.sub(replace, s)
                   for i, s in enumerate(_PROTECTED.split(text)))


def formal_terms(text):
    """Known phrase matches, not a comprehensive difficulty dictionary."""
    return list(dict.fromkeys(m.group().lower() for m in _PATTERN.finditer(text)))


def structure(text):
    """Descriptive metrics, not a second classifier."""
    words = _WORD.findall(text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if _WORD.search(s)]
    return {"words": len(words), "sentences": len(sentences),
            "words_per_sentence": len(words) / max(1, len(sentences)),
            "formal_terms": len(list(_PATTERN.finditer(text)))}
