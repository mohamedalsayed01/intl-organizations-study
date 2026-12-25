"""Build the course audio timeline from the narration scripts and local MP3s."""
import html
import json
import re
import subprocess
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

from build_data import REQUIRED, TITLES, read, render_markdown

ROOT = Path(__file__).resolve().parent
CONTENT = ROOT / "course_content"


def transcribe(model: WhisperModel, path: Path) -> list[tuple[float, float, str]]:
    pcm = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1",
        "-f", "f32le", "pipe:1",
    ])
    segments, _ = model.transcribe(
        np.frombuffer(pcm, dtype=np.float32), language="ar", word_timestamps=True,
        beam_size=3, condition_on_previous_text=False,
    )
    return [(w.start, w.end, w.word.strip()) for s in segments for w in s.words or []]

# One starting heading per narration paragraph, in recording order.
# Repeated indices share the same heading range.
LAYOUT = {
    "u1": {"d1": [0], "d2": [0], "d3": [0], "b1": [0, 6], "b2": [0],
           "b3": [0, 4], "b4": [0, 3], "b5": [0], "b6": [0, 4], "b21": [0]},
    "u2": {"d4": [0, 0], "d5": [0, 0], "b7": [0, 3, 4], "b8": [0, 3],
           "b9": [0, 4], "b10": [0, 4]},
    "u3": {"d6": [0, 0, 0], "b11": [0, 0, 3, 4], "b12": [0, 3, 4, 5, 6], "b13": [0, 3, 4, 5, 6]},
    "u4": {"d7": [0, 0], "d8": [0, 0], "b14": [0, 3, 7], "b15": [0, 3], "b16": [0, 6],
           "b17": [0], "b18": [0, 4], "b19": [0], "b20": [0]},
    "u5": {"t1": [0]*4, "t2": [0]*4, "t3": [0, 0], "t4": [0, 0], "t5": [0, 0],
           "c1": [0], "c2": [0], "c3": [0, 2]},
    "u6": {"r1": [0, 5], "r2": [0, 4], "r3": [0], "r4": [0, 2], "r5": [0, 2, 5],
           "r6": [0], "r7": [0], "r8": [0, 6], "r9": [0, 2], "r10": [0, 2]},
    "u7": {"r11": [0, 1, 1, 2, 2], "r12": [0, 3, 4, 5, 6], "r13": [0],
           "r14": [0, 1, 3], "r15": [0, 2, 4]},
    "u8": {"paper": [0, 1, 1, 2, 3, 3, 4, 4, 4, 4, 5, 6] + [7]*9},
}

FOLD = str.maketrans("أإآٱىة٠١٢٣٤٥٦٧٨٩", "اااايه0123456789")


def normalize(word: str) -> str:
    return "".join(c for c in word.lower().translate(FOLD) if c.isalnum() and c != "ـ")


STOP = {normalize(w) for w in """
على إلى عند كان كانت يكون تكون ممكن لازم بعد قبل بين غير حتى اللي هذا هذه ذلك تلك
ومن وفي فإن أما لكن مع ولا فلا ومنه عن منها منه فيه فيها بها به كما أنها أنه لأن لو
كل أي إيه هنا هناك كده يعني طيب عشان علشان لما ليها لهم لها وهو وهي هما تحت فوق
عليه عليها أثناء أيضا أحد إذا مثل يتم حيث أكثر نفس دون أول ثاني فقط قد خلال سوف
""".split()}


def anchors(script: list[str], heard: list[str]) -> list[tuple[int, int]]:
    """Banded global alignment. Use similar spellings to guide the path."""
    a, b = list(map(normalize, script)), list(map(normalize, heard))
    n, m = len(a), len(b)
    width = max(60, abs(n - m) + 20)
    previous = [-2*j for j in range(m+1)]
    moves = [bytearray(m+1) for _ in range(n+1)]
    for i, x in enumerate(a, 1):
        center = round(i*m/n)
        row = [-2*i] + [-10**9]*m
        for j in range(max(1, center-width), min(m, center+width)+1):
            y = b[j-1]
            similar = len(x) >= 4 and len(y) >= 4 and (x[:3] == y[:3] or x[-3:] == y[-3:])
            score = 5 if x == y and x else 1 if similar else -2
            choices = (previous[j-1]+score, previous[j]-2, row[j-1]-2)
            row[j] = max(choices)
            moves[i][j] = choices.index(row[j])
        previous = row
    pairs = []
    i, j = n, m
    while i and j:
        move = moves[i][j]
        if move == 0:
            x, y = a[i-1], b[j-1]
            if (x and x == y) or (min(len(x), len(y)) >= 4 and SequenceMatcher(None, x, y).ratio() >= .8):
                pairs.append((i-1, j-1))
        i -= move != 2
        j -= move != 1
    return pairs[::-1]


def align(script: list[str], heard: list[tuple[float, float, str]],
          duration: float) -> list[list]:
    pairs = anchors(script, [w[2] for w in heard])
    if len(pairs) < len(script)*0.2:
        raise ValueError(f"Too few matching words ({len(pairs)}/{len(script)})")
    # Interpolate starts between reliable matches. Keep the actual end of a
    # matched word where possible so pauses don't extend its spoken duration.
    starts = {0: 0.0}
    ends = {}
    last_i, last_t = 0, 0.0
    for i, j in pairs:
        start, end, _ = heard[j]
        if start < last_t + .04*(i-last_i) or duration-start < .04*(len(script)-i):
            continue
        if end <= start:
            continue
        starts[i] = start
        ends[i] = end
        last_i, last_t = i, start
    starts[len(script)] = duration
    times = np.interp(range(len(script)+1), list(starts), list(starts.values())).tolist()
    print(f"{len(script)} words, {len(ends)} timestamp anchors")
    return [[round(times[i], 3), round(min(ends.get(i, times[i+1]), times[i+1]), 3), w]
            for i, w in enumerate(script)]


def add_terms(words: list[list], markup: str) -> None:
    visible = html.unescape(re.sub(r"<[^>]+>", " ", markup))
    terms = {}
    for term in re.findall(r"[\w\u064b-\u065f]+", visible):
        key = normalize(term)
        if len(key) >= 3 and key not in STOP and not key.isdecimal():
            terms.setdefault(key, term)
    for entry in words:
        spoken = entry[2].strip("«»'\"(),.:;؟!،؛")
        key = normalize(spoken)
        term = terms.get(key)
        if not term and key.startswith(("و", "ف", "ب", "ل")) and len(key) >= 5:
            term = terms.get(key[1:])
        if term:
            entry.append(1 if term == spoken else term)


def make_track(number: int, heard: list[tuple[float, float, str]]) -> dict:
    uid = f"u{number}"
    src = f"audio/{uid}.mp3"
    duration = round(float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", str(ROOT / src),
    ])), 2)
    script = (ROOT / f"aistudio_scripts/{uid}.txt").read_text("utf-8-sig").strip()
    paragraphs = re.split(r"\n\s*\n", script)
    words = align(script.split(), heard, duration)
    book = 1 if number <= 5 else 2 if number <= 7 else 3
    sections = {s["id"]: s for s in read(REQUIRED[book-1]) if s["unitId"] == uid}
    layout = LAYOUT[uid]
    if sections.keys() != layout.keys() or len(paragraphs) != sum(map(len, layout.values())):
        raise ValueError(f"{uid}: update paragraph layout for changed course content")
    cues = []
    offset = 0
    for sid, indices in layout.items():
        segments = re.split(r"(?=<h[23]\b)", render_markdown(sections[sid]["markdown"]))[1:]
        for lo in indices:
            hi = next((k for k in indices if k > lo), len(segments)) - 1
            if not 0 <= lo <= hi < len(segments):
                raise ValueError(f"{sid}: invalid heading range {lo}-{hi}")
            paragraph = paragraphs[len(cues)]
            end = offset + len(paragraph.split())
            chunk = words[offset:end]
            add_terms(chunk, "".join(segments[lo:hi+1]))
            cues.append(dict(start=chunk[0][0] if offset else 0,
                             end=words[end][0] if end < len(words) else duration,
                             sectionId=sid, headings=[lo, hi], text=paragraph, words=chunk))
            offset = end
    minutes, seconds = divmod(round(duration), 60)
    title = f"الوحدة {number}: {TITLES[number-1]} ({minutes:02}:{seconds:02})"
    return dict(id=f"track-{uid}", book=f"book{book}", title=title,
                src=src, duration=duration, cues=cues)


def main() -> None:
    model = WhisperModel("base", device="cpu", compute_type="int8", local_files_only=True)
    tracks = []
    for number in range(1, len(LAYOUT) + 1):
        heard = transcribe(model, ROOT / f"audio/u{number}.mp3")
        tracks.append(make_track(number, heard))
    save_tracks(tracks)


def save_tracks(tracks: list[dict]) -> None:
    (CONTENT / "audio_cues.json").write_text(
        json.dumps(tracks, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
