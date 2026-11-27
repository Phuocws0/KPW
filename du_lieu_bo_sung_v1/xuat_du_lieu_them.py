"""Ghép nhãn đã đọc với review nguồn và kiểm tra trước khi xuất CSV."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

from chon_review import DATA, SOURCE, WORK, digest

OUT = Path(__file__).resolve().parent
ASPECTS = {'n': 'nhan_vien', 's': 'sach_se', 'v': 'vi_tri', 'p': 'phong',
           'g': 'gia_tri', 'a': 'an_uong', 't': 'tien_nghi'}
LABELS = [f'{a}_{s}' for a in ASPECTS.values() for s in ('nhac', 'khen', 'che')]
GROUPS = ['khen_che_cung_khia_canh', 'nham_doi_tuong_hoac_pham_vi',
          'bang_chung_gian_tiep_hoac_hiem', 'nhieu_khia_canh_cam_xuc_trai_chieu',
          'khong_dau_hoac_viet_tat']
TARGET = dict(zip(GROUPS, [175, 125, 100, 75, 25]))
EXCLUDED = {5893, 1115, 5924, 758, 2566, 863, 6076, 1657, 3193, 6089, 173,
            4532, 1741, 2491, 2385, 5460, 1087, 5792, 5225, 4886}


def training_text(s):
    s = re.sub(r'(?<!\w)(?:\d+|[mM]ột|[hH]ai|[bB]a|[bB]ốn|[nN]ăm)\s*(?:sao|stars?)\b'
               r'|(?<!\w)[1-5]\s*\*(?!\w)|(?<!\w)(?:\d+(?:[.,]\d+)?\s*/\s*(?:5|10)|10\s+điểm)(?!\w)',
               '[SO]', s, flags=re.I)
    s = re.sub(r'(?i:\b(?:bạn|anh|chị|cô|chú|em|ông|bà|mr\.?|ms\.?|tên))\s+'
               r'([A-ZÀ-ỸĐ][a-zà-ỹđ]+(?:[ -][A-ZÀ-ỸĐ][a-zà-ỹđ]+){0,3})',
               lambda m: m.group(0)[:m.start(1) - m.start()] + '[TEN]', s)
    return s


def to_bits(annotation):
    matches = re.findall(r'([nsvpagt])([+*0-])', annotation)
    if ''.join(a + s for a, s in matches) != annotation or len(dict(matches)) != len(matches):
        raise ValueError(f'Mã nhãn sai: {annotation}')
    marked = dict(matches)
    bits = {}
    for a, name in ASPECTS.items():
        sentiment = marked.get(a)
        bits[f'{name}_nhac'] = int(sentiment is not None)
        bits[f'{name}_khen'] = int(sentiment in ('+', '*'))
        bits[f'{name}_che'] = int(sentiment in ('-', '*'))
    return bits


def write_csv(path, columns, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def main():
    stats = json.loads((WORK / 'screening.json').read_text())
    if any(digest(DATA / name) != sha for name, sha in stats['original_sha256'].items()):
        raise ValueError('Dữ liệu đề đã thay đổi sau khi lọc ứng viên.')
    if digest(SOURCE) != stats['source_sha256']:
        raise ValueError('File review nguồn đã thay đổi sau khi lọc ứng viên.')
    candidates = {r['k']: r for r in json.loads((WORK / 'candidates.json').read_text())}
    annotations = (OUT / 'nhan_codex.tsv').read_text().splitlines()
    additional, provenance = [], []
    counts = Counter()
    seen_candidates, seen_sources = set(), set()
    mixed = Counter()
    for line in annotations:
        key, group_index, *codes = line.split()
        key = int(key)
        if key in EXCLUDED:
            continue
        if key in seen_candidates:
            raise ValueError(f'Ứng viên trùng: {key}')
        seen_candidates.add(key)
        candidate = candidates[key]
        source_id = candidate['source_id']
        if source_id in seen_sources:
            raise ValueError(f'ID nguồn trùng: {source_id}')
        seen_sources.add(source_id)
        group = GROUPS[int(group_index) - 1]
        code = ''.join(codes)
        bits = to_bits(code)
        if group_index == '1' and '*' not in code:
            raise ValueError(f'Mẫu khen chê phải có đủ hai cực tính: {key}')
        if group_index == '4':
            positives = [a for a in ASPECTS.values() if bits[a + '_khen']]
            negatives = [a for a in ASPECTS.values() if bits[a + '_che']]
            if not any(p != n for p in positives for n in negatives):
                raise ValueError(f'Mẫu nhiễu cảm xúc phải có hai khía cạnh khác nhau: {key}')
        counts[group] += 1
        if group_index == '1':
            for a in ASPECTS.values():
                mixed[a] += bits[a + '_khen'] * bits[a + '_che']
        extra_id = f'extra_ta_{source_id}'
        s = training_text(candidate['text'])
        additional.append({'id': extra_id, 'text': s, **bits})
        provenance.append({'id': extra_id, 'source_id': source_id,
            'dong_csv_nguon': candidate['line'], 'nhom_tuyen': group,
            'nhan_bang': 'ChatGPT Codex'})
    if counts != TARGET or len(additional) != 500:
        raise ValueError(f'Số mẫu khác ngân sách tuyển: {counts}')
    if len({r['text'] for r in additional}) != 500:
        raise ValueError('Chuẩn hóa làm trùng review.')
    write_csv(OUT / 'du_lieu_them.csv', ['id', 'text', *LABELS], additional)
    write_csv(OUT / 'nguon_va_nhom_tuyen.csv', list(provenance[0]), provenance)
    stats.update({'so_review': len(additional), 'so_review_theo_nhom_tuyen': dict(counts),
                  'khen_che_cung_khia_canh_trong_nhom_175': dict(mixed),
                  'tong_nhan_duong': {label: sum(r[label] for r in additional) for label in LABELS},
                  'nhan_bang': 'ChatGPT Codex',
                  'csv_sha256': digest(OUT / 'du_lieu_them.csv')})
    (OUT / 'kiem_tra.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
