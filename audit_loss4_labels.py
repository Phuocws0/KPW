"""Rà mẫu lỗi đã đọc và ghi đề xuất riêng; không sửa nhãn hoặc train."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd

import absa_pipeline as absa

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'phan_tich_loss4_fold1_v1'

# Nhận xét chỉ cho nhãn đang xét. Các nhãn khác của cùng review chưa được rà hết.





def main():
    notes = json.loads((ROOT / '.local/audit_notes.json').read_text(encoding='utf-8'))
    decisions, proposals = notes['DECISIONS'], notes['PROPOSALS']
    source = ROOT / 'Data_ABSA_forStudent/Data/train.csv'
    original_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    frame = pd.read_csv(source, dtype={'id': str}, keep_default_na=False).set_index('id', drop=False)
    docx = ROOT / 'Đề KPDLW.docx'
    with zipfile.ZipFile(docx) as archive:
        tree = ET.fromstring(archive.read('word/document.xml'))
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    paragraphs = [''.join(t.text or '' for t in p.findall('.//w:t', ns))
                  for p in tree.findall('.//w:p', ns)]
    text = '\n'.join(paragraphs)
    required_rules = ['tiếng ồn từ bên ngoài', 'phụ thu', 'WiFi',
                      'Khen chê chung cho cả khách sạn', 'DeBai_ABSA.docx']
    if not all(rule in text for rule in required_rules):
        raise ValueError('Bản đề đã thay đổi; đọc lại quy ước trước khi dùng kết luận.')
    with zipfile.ZipFile(ROOT / 'oof_loss4_fold1_v1.zip') as archive:
        prefix = 'pair_base256_vncore_tienich_loss4_v1/'
        split = json.loads(archive.read(prefix + 'fold_0/split.json'))
    train_ids, val_ids = set(split['train_ids']), set(split['oof_ids'])
    samples = pd.read_csv(OUT / 'mau_can_ra_soat.csv')
    if set(samples['id']) != set(decisions) or len(samples) != 18:
        raise ValueError('Danh sách 18 mẫu khác danh sách đã đọc.')
    if not set(decisions) <= val_ids:
        raise ValueError('Phần dữ liệu của mẫu rà soát đã thay đổi.')
    rows = []
    for sample in samples.to_dict(orient='records'):
        rid = sample['id']
        decision, references, rule, reason = decisions[rid]
        if not set(references) <= train_ids:
            raise ValueError(f'Mẫu đối chiếu không thuộc train fold 0: {rid}')
        related = []
        for reference in references:
            row = frame.loc[reference]
            related.append({'id': reference, 'part': 'train_fold0', 'text': row['text'],
                            'positive_labels': [name for name in absa.LABELS if row[name] == 1]})
        if int(frame.loc[rid, sample['nhan']]) != sample['nhan_goc']:
            raise ValueError('Nhãn gốc đã thay đổi.')
        rows.append({**sample, 'quyet_dinh': decision, 'ly_do': reason, 'quy_uoc': rule,
                     'part': 'validation_fold0', 'label_changed': False,
                     'training_references': related})
    proposals = []
    for proposal in proposals:
        rid = proposal['id']
        if rid not in train_ids or rid in val_ids:
            raise ValueError('Đề xuất sửa phải thuộc phần train fold 0.')
        row = frame.loc[rid]
        updated = row[absa.LABELS].copy()
        for label, change in proposal['changes'].items():
            if int(row[label]) != change['before']:
                raise ValueError(f'Nhãn trước sửa không đúng: {rid}/{label}')
            updated[label] = change['after']
        shaped = updated.to_numpy(dtype=int).reshape(7, 3)
        if ((shaped[:, 0] == 0) & shaped[:, 1:].any(axis=1)).any():
            raise ValueError('Đề xuất vi phạm nhãn nhắc.')
        if proposal['evidence'].casefold() not in absa.normalize(row['text']).casefold():
            raise ValueError('Không tìm thấy câu bằng chứng trong review gốc.')
        proposals.append({**proposal, 'part': 'train_fold0', 'text': row['text'],
                          'text_sha256': hashlib.sha256(row['text'].encode()).hexdigest()})
    counts = dict(Counter(r['quyet_dinh'] for r in rows))
    base = {'train_sha256': original_sha, 'source_document': docx.name,
            'source_document_sha256': hashlib.sha256(docx.read_bytes()).hexdigest(),
            'full_boundary_document_available': False,
            'full_boundary_document': 'DeBai_ABSA.docx', 'fold': 0,
            'training_changes_applied': False, 'model_training_started': False,
            'tool': 'Codex', 'user_instruction': 'làm đi',
            'scope': 'Rà 18 mẫu lỗi theo đề và dữ liệu train; không sửa CSV gốc.'}
    review = {**base, 'n_review_label_pairs': len(rows), 'counts': counts,
              'limitation': 'Đây là 18 mẫu đã chọn để đọc, không đại diện tỷ lệ lỗi toàn bộ validation.',
              'reviews': rows}
    proposed = {**base, 'enabled': False, 'n_reviews': len(proposals),
                'n_label_bits': sum(len(p['changes']) for p in proposals),
                'note': 'Đề xuất để xem lại; chưa được notebook nào đọc hoặc áp dụng. Không dùng để sửa nhãn validation/holdout.',
                'proposals': proposals}
    absa.dump_json(OUT / 'ra_soat_18_mau.json', review)
    absa.dump_json(OUT / 'de_xuat_sua_nhan_train_fold0.json', proposed)
    lines = [
        'Đã rà 18 cặp review-nhãn trên validation fold 1, theo bản Đề KPDLW.docx hiện có.',
        'Chưa có DeBai_ABSA.docx chứa quy ước ranh giới đầy đủ. Người dùng xác nhận chỉ có bản đề hiện tại.',
        '',
        f"{counts['giu_nhan']} mẫu có căn cứ giữ nhãn và điều tra model bỏ sót.",
        f"{counts['cho_quy_uoc']} mẫu cần quy ước ranh giới hoặc cảm xúc, giữ nhãn hiện tại.",
        f"{counts['nghi_nhan']} mẫu có nhãn chưa thấy đủ bằng chứng, chưa thay nhãn validation.",
        '',
        'Điểm cần sửa trong nhận định trước: hồ bơi dơ không đủ để ép tiện nghi chê=0.',
        'train_1925 có sạch sẽ chê và tiện nghi chê; train_4562 chỉ có sạch sẽ chê.',
        'Không kết luận tỷ lệ nhãn sai từ 18 mẫu đã chọn.',
        '',
        'Ba đề xuất sửa riêng cho phần train fold 1 (chưa áp dụng):',
    ]
    for proposal in proposals:
        changes = ', '.join(f"{label}: {value['before']} -> {value['after']}"
                            for label, value in proposal['changes'].items())
        lines.append(f"- {proposal['id']}: {changes}. Bằng chứng: {proposal['evidence']}.")
    lines += ['', 'Chưa đáng train một lượt chỉ để sửa ba review này.',
              'Giữ tiện ích v1 làm mốc, giữ mục 7 của loss4 v1 tắt.',
              'Trước lần train tiếp, mở rộng rà nhóm lỗi trong phần train và tách riêng các trường hợp cần quy ước.',
              'Không thêm hoặc viết lại 18 câu validation này vào phần train.',
              'Các kết luận chi tiết và ID mẫu đối chiếu nằm trong ra_soat_18_mau.json.',
              'CSV gốc, nhãn validation và holdout giữ nguyên. Không train model.']
    (OUT / 'ket_luan_ra_soat.txt').write_text('\n'.join(lines) + '\n')
    if hashlib.sha256(source.read_bytes()).hexdigest() != original_sha:
        raise ValueError('CSV gốc thay đổi trong lúc rà soát.')
    print(json.dumps({'review_counts': counts, 'training_proposals': len(proposals),
                      'proposed_bits': proposed['n_label_bits'], 'original_csv_unchanged': True,
                      'changes_applied': False}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
