"""Align verbatim read-along MP3s in audio_read/ with read_scripts/*.txt using faster-whisper.

Outputs course_content/read_cues.json:
{ "<sectionId>": { "src": "audio_read/<id>.mp3", "duration": <float>, "words": [[start, end, word], ...] } }
Resumable: skips sections already aligned with matching duration.
"""
import json, os, re, subprocess, sys, unicodedata
from difflib import SequenceMatcher
import numpy as np
from faster_whisper import WhisperModel

sys.stdout.reconfigure(encoding='utf-8')
BASE = r'C:\Users\CleaR\Downloads\حقوق\2026-12-26 - المنظمات الدولية\تصميم'
AUDIO_DIR = os.path.join(BASE, 'audio_read')
SCRIPT_DIR = os.path.join(BASE, 'read_scripts')
OUT_PATH = os.path.join(BASE, 'course_content', 'read_cues.json')

STOP_RE = re.compile(r'[\u064B-\u065F\u0670\u0640]')

def norm(w):
    w = unicodedata.normalize('NFKC', w)
    w = STOP_RE.sub('', w)
    w = re.sub(r'[أإآٱ]', 'ا', w)
    w = w.replace('ى', 'ي').replace('ة', 'ه').replace('ؤ', 'و').replace('ئ', 'ي')
    w = re.sub(r'[^\w\u0600-\u06FF]', '', w)
    return w.lower()

def get_duration(mp3):
    out = subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1', mp3
    ], text=True).strip()
    return float(out)

def decode_pcm(mp3):
    raw = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-i', mp3,
        '-f', 'f32le', '-ac', '1', '-ar', '16000', '-'
    ])
    return np.frombuffer(raw, dtype=np.float32)

def align_words(script_words, whisper_words, duration):
    n = len(script_words)
    if n == 0:
        return []
    s_norm = [norm(w) for w in script_words]
    w_norm = [norm(w[2]) for w in whisper_words]
    sm = SequenceMatcher(None, s_norm, w_norm, autojunk=False)
    anchors = {}
    for block in sm.get_matching_blocks():
        if block.size == 0:
            continue
        for k in range(block.size):
            si, wi = block.a + k, block.b + k
            anchors[si] = (whisper_words[wi][0], whisper_words[wi][1])

    # Interpolate missing words linearly between anchors
    times = [None] * n
    sorted_keys = sorted(anchors.keys())
    for k in sorted_keys:
        times[k] = anchors[k]

    # Leading gap
    if sorted_keys:
        first_k = sorted_keys[0]
        if first_k > 0:
            t_end = max(0.05, times[first_k][0])
            step = t_end / first_k
            for i in range(first_k):
                times[i] = (i * step, (i + 1) * step)
        # Interior gaps
        for idx in range(len(sorted_keys) - 1):
            a, b = sorted_keys[idx], sorted_keys[idx + 1]
            if b - a > 1:
                t0 = times[a][1]
                t1 = max(t0 + 0.01, times[b][0])
                weights = [max(1, len(script_words[i])) for i in range(a + 1, b)]
                tot = sum(weights)
                cur = t0
                for j, i in enumerate(range(a + 1, b)):
                    dt = (t1 - t0) * weights[j] / tot
                    times[i] = (cur, cur + dt)
                    cur += dt
        # Trailing gap
        last_k = sorted_keys[-1]
        if last_k < n - 1:
            t0 = times[last_k][1]
            t1 = max(t0 + 0.05, duration)
            step = (t1 - t0) / (n - 1 - last_k)
            for idx, i in enumerate(range(last_k + 1, n)):
                times[i] = (t0 + idx * step, t0 + (idx + 1) * step)
    else:
        step = duration / n
        for i in range(n):
            times[i] = (i * step, (i + 1) * step)

    result = []
    for i, w in enumerate(script_words):
        st, en = times[i]
        st = round(max(0.0, min(st, duration)), 3)
        en = round(max(st + 0.01, min(en, duration)), 3)
        result.append([st, en, w])
    return result, len(anchors)

def main():
    existing = json.load(open(OUT_PATH, encoding='utf-8')) if os.path.exists(OUT_PATH) else {}
    target_ids = sys.argv[1:] if len(sys.argv) > 1 else None
    mp3s = sorted(f[:-4] for f in os.listdir(AUDIO_DIR) if f.endswith('.mp3') and not re.search(r'_p\d+$', f[:-4]))
    if target_ids:
        mp3s = [m for m in mp3s if m in target_ids]

    to_process = []
    for sid in mp3s:
        mp3 = os.path.join(AUDIO_DIR, f'{sid}.mp3')
        dur = get_duration(mp3)
        if sid in existing and abs(existing[sid].get('duration', 0) - dur) < 0.2 and existing[sid].get('words'):
            continue
        to_process.append((sid, mp3, dur))

    if not to_process:
        print(f'All {len(mp3s)} read-along tracks already aligned.')
        return

    print(f'Loading faster-whisper base (cpu int8) for {len(to_process)} track(s)...')
    model = WhisperModel('base', device='cpu', compute_type='int8')

    for sid, mp3, dur in to_process:
        txt_path = os.path.join(SCRIPT_DIR, f'{sid}.txt')
        if not os.path.exists(txt_path):
            print(f'SKIP {sid}: missing {txt_path}')
            continue
        text = open(txt_path, encoding='utf-8').read()
        script_words = text.split()
        pcm = decode_pcm(mp3)
        segments, _ = model.transcribe(pcm, word_timestamps=True, language='ar')
        w_words = []
        for seg in segments:
            for wd in (seg.words or []):
                w_words.append((wd.start, wd.end, wd.word.strip()))
        aligned, n_anc = align_words(script_words, w_words, dur)
        existing[sid] = {
            'src': f'audio_read/{sid}.mp3',
            'duration': round(dur, 2),
            'words': aligned
        }
        print(f'ALIGNED {sid:10s}: {dur:6.2f}s | {len(aligned):4d} words | {n_anc:4d} anchors ({100*n_anc/max(1,len(aligned)):.0f}%)')
        with open(OUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False)

    print(f'SAVED {OUT_PATH} ({len(existing)} sections total)')

if __name__ == '__main__':
    main()

