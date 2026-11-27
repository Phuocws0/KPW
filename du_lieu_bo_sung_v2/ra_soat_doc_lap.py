"""Chuẩn bị lượt gán nhãn mù, đo đồng thuận và áp dụng quyết định của người rà."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import unicodedata
import zipfile


HERE = Path(__file__).resolve().parent
V1 = HERE.parent / 'du_lieu_bo_sung_v1'
SOURCE = V1 / 'du_lieu_them.csv'
GOLD = HERE.parent / 'Data_ABSA_forStudent/Data/train.csv'
ASPECTS = ['nhan_vien', 'sach_se', 'vi_tri', 'phong', 'gia_tri', 'an_uong', 'tien_nghi']
LABELS = [f'{a}_{p}' for a in ASPECTS for p in ('nhac', 'khen', 'che')]
COLUMNS = ['id', 'text', *LABELS]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f'{path.name}: sai thứ tự 23 cột.')
        rows = list(reader)
    if len({r['id'] for r in rows}) != len(rows) or any(not row['id'] or not row['text'].strip() for row in rows):
        raise ValueError(f'{path.name}: thiếu nội dung hoặc ID trùng.')
    for r in rows:
        if any(r[col] not in {'0', '1'} for col in LABELS):
            raise ValueError(f'{path.name}: nhãn không phải 0/1 ở {r["id"]}.')
        check_parent({col for col in LABELS if r[col] == '1'}, r['id'])
    return rows


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Khóa JSON bị lặp: {key}')
        result[key] = value
    return result


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique_keys)
                if not isinstance(row, dict):
                    raise ValueError('Mỗi dòng phải là một object JSON.')
            except ValueError as e:
                raise ValueError(f'{path.name}:{number}: {e}') from e
            yield row


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_jsonl(path, rows):
    atomic_text(path, ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def prepare(work, source):
    rows = read_csv(source)
    if len(rows) != 500:
        raise ValueError('Bản Data500 v1 cần đúng 500 review.')
    random.Random(20261126).shuffle(rows)
    pairs = [(f'r{i:04}', row) for i, row in enumerate(rows, 1)]
    packet = work / 'luot_gan_nhan_mu'
    items = [{'review_id': key, 'text': row['text']} for key, row in pairs]
    write_jsonl(packet / 'review_mu.jsonl', items)
    atomic_text(packet / 'huong_dan_gan_nhan.txt', (HERE / 'HUONG_DAN_GAN_NHAN.txt').read_text(encoding='utf-8'))
    write_json(work / '_mapping.json', {
        'source_sha256': sha(source), 'blind_sha256': sha(packet / 'review_mu.jsonl'),
        'map': {key: row['id'] for key, row in pairs},
    })
    zip_path = work / 'gui_nguoi_gan_nhan_doc_lap.zip'
    tmp = zip_path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in ('review_mu.jsonl', 'huong_dan_gan_nhan.txt'):
            z.write(packet / name, arcname=name)
    tmp.replace(zip_path)
    print(f'Gói gán nhãn mù: {zip_path} ({len(items)} review).')


def load_blind(work, source):
    old = {r['id']: r for r in read_csv(source)}
    mfile = work / '_mapping.json'
    state = json.loads(mfile.read_text(encoding='utf-8'))
    if state['source_sha256'] != sha(source) or state['blind_sha256'] != sha(work / 'luot_gan_nhan_mu/review_mu.jsonl'):
        raise ValueError('Dữ liệu nguồn hoặc gói gán nhãn mù đã thay đổi.')
    mapping = state['map']
    if len(mapping) != 500 or len(old) != 500 or set(mapping.values()) != old.keys():
        raise ValueError('Bảng nối ID thiếu hoặc lặp review.')
    return old, mapping


def canonical(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def verify_quotes(evidence, text, key):
    if not isinstance(evidence, str) or not canonical(evidence):
        raise ValueError(f'{key}: thiếu trích đoạn cho nhãn dương.')
    if canonical(evidence) not in canonical(text):
        raise ValueError(f'{key}: trích đoạn không có trong văn bản review.')


def check_parent(positive, key):
    for label in positive:
        name, polarity = label.rsplit('_', 1)
        if polarity != 'nhac' and f'{name}_nhac' not in positive:
            raise ValueError(f'{key}: {label}=1 cần {name}_nhac=1.')


def parse_blind(paths, old, mapping):
    annotated = {}
    for path in paths:
        for row in read_jsonl(path):
            key = row.get('review_id')
            if not isinstance(key, str) or key not in mapping or key in annotated:
                raise ValueError(f'{path.name}: ID mù sai hoặc trùng: {key}')
            labels = row.get('labels')
            uncertain = row.get('uncertain', {})
            if not isinstance(labels, dict) or not isinstance(uncertain, dict):
                raise ValueError(f'{key}: labels và uncertain phải là object.')
            if (labels.keys() | uncertain.keys()) - set(LABELS):
                raise ValueError(f'{key}: có tên nhãn ngoài 21 nhãn.')
            for label, reason in uncertain.items():
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError(f'{key}/{label}: thiếu lý do ghi nhãn chưa chắc.')
            for label, evidence in labels.items():
                verify_quotes(evidence, old[mapping[key]]['text'], f'{key}/{label}')
            check_parent(labels, key)
            annotated[key] = {'review_id': key, 'labels': labels, 'uncertain': uncertain}
    missing = mapping.keys() - annotated.keys()
    if missing:
        raise ValueError(f'Chưa đủ 500 review. Thiếu {len(missing)} ID, ví dụ {sorted(missing)[:5]}.')
    return annotated


def binary_metrics(counts):
    n00, n01, n10, n11 = [counts[i] for i in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    total = n00 + n01 + n10 + n11
    p_agree = (n00 + n11) / total
    p_chance = ((n00+n01)*(n00+n10) + (n10+n11)*(n01+n11))/total**2
    denominator = 2*n11 + n10 + n01
    return {'both_0': n00, 'v1_0_blind_1': n01, 'v1_1_blind_0': n10, 'both_1': n11,
            'v1_positive': n10+n11, 'blind_positive': n01+n11,
            'accuracy': p_agree, 'cohen_kappa': (p_agree-p_chance)/(1-p_chance) if p_chance != 1 else None,
            'f1_positive': 2*n11/denominator if denominator else None}


def features(text):
    words = re.findall(r'[^\W\d_]+', canonical(text).casefold(), flags=re.UNICODE)
    return set(words) | {f'{a} {b}' for a, b in zip(words, words[1:])}


class GoldExamples:
    def __init__(self, gold):
        self.rows = read_csv(gold)
        self.index = defaultdict(list)
        self.sizes = []
        for i, r in enumerate(self.rows):
            terms = features(r['text'])
            self.sizes.append(math.sqrt(max(1, len(terms))))
            for word in terms:
                self.index[word].append(i)

    def near(self, text, labels):
        scores = defaultdict(float)
        for term in sorted(features(text)):
            found = self.index.get(term, [])
            weight = math.log((1+len(self.rows))/(1+len(found)))
            for i in found:
                scores[i] += weight / self.sizes[i]
        ordered = sorted(scores, key=lambda i: (-scores[i], self.rows[i]['id']))
        result = {}
        for label in labels:
            cases = []
            for bit in ('1', '0'):
                match = next((self.rows[i] for i in ordered if self.rows[i][label] == bit), None)
                if match:
                    cases.append({'id':match['id'], 'label':int(bit), 'excerpt': canonical(match['text'])[:420]})
            result[label] = cases
        return result


def review_queue(old, mapping, annotation, audit_path):
    prior = {}
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        for group in ('de_xuat_sua', 'can_chot_quy_uoc'):
            for note in audit[group]:
                prior[note['id']] = {'group':group, 'note':note['nhan_xet']}
    items = []
    required = {}
    for key, rid in mapping.items():
        a, r = annotation[key], old[rid]
        disagreements = [lab for lab in LABELS if (r[lab] == '1') != (lab in a['labels'])]
        flags = set(disagreements) | a['uncertain'].keys()
        if rid in prior:
            flags.update(lab for lab in LABELS if lab.startswith('tien_nghi_'))
        if flags:
            required[key] = [lab for lab in LABELS if lab in flags]
            items.append((key, rid, required[key], disagreements, prior.get(rid)))
    return items, required


def compare(work, source, gold, audit, paths):
    old, mapping = load_blind(work, source)
    annotation = parse_blind(paths, old, mapping)
    table, pooled = {}, Counter()
    for label in LABELS:
        counts = Counter((int(old[rid][label]), int(label in annotation[key]['labels']))
                         for key, rid in mapping.items())
        table[label] = binary_metrics(counts)
        pooled.update(counts)
    def macro(metric):
        valid = [r[metric] for r in table.values() if r[metric] is not None]
        return sum(valid)/len(valid) if valid else None

    queue_data, required = review_queue(old, mapping, annotation, audit)
    by_review = {key: row for key, row in annotation.items() if key in required}
    examples = GoldExamples(gold) if required else None
    queue, template = [], []
    for key, rid, needed, disagreements, prior in queue_data:
        text = old[rid]['text']
        record = by_review[key]
        queue.append({'review_id':key, 'id':rid, 'text':text,
            'labels_to_review':needed, 'disagreements':disagreements,
            'v1':{lab:int(old[rid][lab]) for lab in LABELS},
            'blind':{lab:int(lab in record['labels']) for lab in LABELS},
            'blind_evidence':record['labels'], 'blind_uncertain':record['uncertain'],
            'prior_review':prior, 'gold_neighbors':examples.near(text, needed)})
        template.append({'review_id':key, 'decisions':{lab:{'value':None, 'reason':'', 'evidence':''} for lab in needed}})

    review_dir = work / 'doi_chieu'
    write_jsonl(review_dir / 'luot_mu_da_xac_thuc.jsonl', (annotation[k] for k in mapping))
    write_jsonl(review_dir / 'hang_doi_nguoi_ra.jsonl', queue)
    write_jsonl(review_dir / 'mau_quyet_dinh_nguoi_ra.jsonl', template)
    stats = {
        'n_reviews':len(mapping), 'n_binary_values':len(mapping)*len(LABELS), 'per_label':table,
        'macro_cohen_kappa':macro('cohen_kappa'), 'macro_f1_positive':macro('f1_positive'),
        'pooled_binary':binary_metrics(pooled),
        'n_reviews_disagree':sum(bool(item['disagreements']) for item in queue),
        'n_reviews_for_human_review':len(queue), 'n_uncertain_annotations':sum(len(r['uncertain']) for r in annotation.values()),
        'source_sha256':sha(source), 'train_goc_sha256':sha(gold),
        'blind_input_files':[{'name':p.name, 'sha256':sha(p)} for p in paths],
        'note':'F1 của lớp dương giữa hai lượt, không phải điểm trên nhãn chuẩn độc lập. Trích đoạn đã đối chiếu nguyên văn. Mẫu train gốc gợi ý bằng độ giống từ, người rà quyết định ý nghĩa.',
    }
    write_json(review_dir / 'do_dong_thuan.json', stats)
    write_json(review_dir / '_trang_thai.json', {
        'source_sha256':sha(source), 'annotation_sha256':sha(review_dir / 'luot_mu_da_xac_thuc.jsonl'),
        'required':required,
    })
    print(f'Đã đối chiếu {len(mapping)} review. Có {len(queue)} review cần người kiểm chứng.')


def finalize(work, source, path, reviewer, reviewer_type='human'):
    old, mapping = load_blind(work, source)
    review_dir = work / 'doi_chieu'
    state = json.loads((review_dir / '_trang_thai.json').read_text(encoding='utf-8'))
    annotation_file = review_dir / 'luot_mu_da_xac_thuc.jsonl'
    if state['source_sha256'] != sha(source) or state['annotation_sha256'] != sha(annotation_file):
        raise ValueError('Dữ liệu sau đối chiếu đã thay đổi. Chạy compare lại.')
    annotation = parse_blind([annotation_file], old, mapping)
    required = state['required']
    adjudications = {}
    for row in read_jsonl(path):
        key = row.get('review_id')
        if not isinstance(key,str) or key not in mapping or key in adjudications:
            raise ValueError(f'Quyết định người rà có ID sai hoặc lặp: {key}')
        adjudications[key] = row
    if missing := required.keys() - adjudications.keys():
        raise ValueError(f'Chưa có người rà {len(missing)} review. Ví dụ {sorted(missing)[:5]}.')

    result, changes, removed, evidence_rows = [], [], [], []
    by_id = {rid:key for key,rid in mapping.items()}
    for rid,r in old.items():
        key = by_id[rid]
        review = adjudications.get(key,{})
        decisions = review.get('decisions', {})
        drop_reason = review.get('drop_reason')
        if drop_reason is not None:
            if not isinstance(drop_reason,str) or not drop_reason.strip() or decisions:
                raise ValueError(f'{key}: nếu loại cả review thì chỉ điền drop_reason.')
            removed.append({'id':rid, 'reason':drop_reason})
            continue
        if not isinstance(decisions,dict) or decisions.keys() - set(LABELS):
            raise ValueError(f'{key}: decisions có dạng hoặc tên nhãn sai.')
        if needed := set(required.get(key,[])) - decisions.keys():
            raise ValueError(f'{key}: chưa có quyết định cho {sorted(needed)}.')
        evidence = dict(annotation[key]['labels'])
        for label, decision in decisions.items():
            if not isinstance(decision,dict):
                raise ValueError(f'{key}/{label}: quyết định phải là object.')
            value, reason = decision.get('value'), decision.get('reason')
            if type(value) is not int or value not in (0,1) or not isinstance(reason,str) or not reason.strip():
                raise ValueError(f'{key}/{label}: cần giá trị 0/1 và lý do.')
            if value:
                quote = decision.get('evidence')
                verify_quotes(quote, r['text'], f'{key}/{label}')
                evidence[label] = quote
            else:
                evidence.pop(label,None)
        check_parent(evidence,key)
        final = {lab:int(lab in evidence) for lab in LABELS}
        for lab in LABELS:
            if final[lab] != int(r[lab]):
                changes.append({'id':rid, 'label':lab, 'before':int(r[lab]), 'after':final[lab],
                    'reason':decisions[lab]['reason'], 'evidence':evidence.get(lab)})
        result.append({'id':rid, 'text':r['text'], **final})
        evidence_rows.append({'id':rid, 'labels':evidence})
    dst = work / 'data500_clean_v2.csv'
    tmp = dst.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(result)
    tmp.replace(dst)
    write_jsonl(work / 'bang_chung_nhan_duong_v2.jsonl', evidence_rows)
    write_json(work / 'lich_su_thay_doi_v2.json', {
        'reviewer':reviewer, 'reviewer_type':reviewer_type,
        'source_sha256':sha(source), 'output_sha256':sha(dst),
        'annotation_sha256':sha(annotation_file),
        'n_reviews_adjudicated':len(adjudications),
        'n_label_decisions':sum(len(row.get('decisions', {})) for row in adjudications.values()),
        'adjudications_sha256':sha(path), 'n_reviews':len(result), 'n_changed_labels':len(changes),
        'changed_labels':changes, 'removed_reviews':removed,
    })
    print(f'Đã xuất {dst} ({len(result)} review, sửa {len(changes)} giá trị nhãn, loại {len(removed)} review).')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=HERE)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--gold', type=Path, default=GOLD)
    parser.add_argument('--audit', type=Path, default=V1/'ra_soat_nhan_tien_nghi.json')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    c = sub.add_parser('compare')
    c.add_argument('annotations', nargs='+', type=Path)
    f = sub.add_parser('finalize')
    f.add_argument('adjudications', type=Path)
    f.add_argument('--reviewer', required=True, help='Tên hoặc mã bên đã đưa ra các quyết định.')
    f.add_argument('--reviewer-type', choices=('human', 'assistant'), default='human',
                   help='Ghi rõ quyết định do người rà hay trợ lý thực hiện.')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.work,args.source)
    elif args.command == 'compare':
        compare(args.work,args.source,args.gold,args.audit,args.annotations)
    else:
        if not args.reviewer.strip():
            parser.error('--reviewer không được để trống.')
        finalize(args.work,args.source,args.adjudications,args.reviewer,args.reviewer_type)


if __name__ == '__main__':
    main()
