"""Chọn review ứng viên từ bản TripAdvisor tiếng Việt đã có trên máy."""
import csv
import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'Data_ABSA_forStudent' / 'Data'
SOURCE = ROOT.parent / 'NLP/data/tripadvisor_vi_reviews.csv'
WORK = Path('/tmp/kpw_absa_extra_v1')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def plain(s):
    return ''.join(c for c in unicodedata.normalize('NFD', s.lower().replace('đ', 'd'))
                   if not unicodedata.combining(c))


def clean(text, hotel):
    s = unicodedata.normalize('NFC', html.unescape(text))
    s = ' '.join(s.split())
    s = re.sub(r'https?://\S+|www\.\S+', '[URL]', s, flags=re.I)
    s = re.sub(r'\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b', '[EMAIL]', s, flags=re.I)
    s = re.sub(r'(?<!\w)(?:\+84|0)(?:[ .-]?\d){9,10}(?!\d)', '[SO]', s)
    if len(hotel.strip()) >= 4:
        s = re.sub(r'(?<!\w)' + re.escape(hotel.strip()) + r'(?!\w)', '[TEN]', s, flags=re.I)
    return s


def signature(text):
    text = re.sub(r'\[(?:TEN|SO|EMAIL|URL)\]', ' ', text, flags=re.I)
    return tuple(re.findall(r'[a-z0-9]+', plain(text)))


def shingles(words):
    return set(zip(words, words[1:], words[2:]))


class DuplicateFilter:
    def __init__(self):
        self.exact = set()
        self.index = defaultdict(list)
        self.sizes = []

    def add(self, words):
        if not words or words in self.exact:
            return
        self.exact.add(words)
        grams = shingles(words)
        i = len(self.sizes)
        self.sizes.append(len(grams))
        for g in grams:
            self.index[g].append(i)

    def matches(self, words):
        if words in self.exact:
            return True
        grams = shingles(words)
        overlap = Counter(i for gram in grams for i in self.index.get(gram, ()))
        for i, shared in overlap.items():
            size = self.sizes[i]
            smaller = min(len(grams), size)
            if smaller >= 4 and (shared >= 0.74 * smaller or
                    shared >= 0.52 * (len(grams) + size - shared)):
                return True
        return False


LOCATION = r'vi tri|gan bien|sat bien|doi dien bien|trung tam|pho co|san bay|\bhem\b|\bngo\b|duong vao|di bo|bai tam|giao thong|kho tim|khuat|xung quanh|cach xa'
LOC_POS = r'vi tri (?:dep|tot|thuan|ly tuong)|gan (?:bien|trung tam|pho co|cho|san bay)|sat bien|doi dien bien|trung tam|thuan tien|de di|yen tinh|tien di|gan nhieu|di bo (?:ra|den)|buoc chan'
LOC_NEG = r'\bxa\b|kho tim|khuat|khong gan|\bon\b|hem (?:nho|hep)|ngo (?:nho|hep)|bat tien|kho (?:di|vao)|xac xoi|duong (?:hep|nho)|it (?:quan|hang)|khong tien|hoi vat va|phai (?:di bo|bang qua|vong)'
AMENITY = r'ho boi|be boi|wifi|wi fi|\bspa\b|\bgym\b|phong tap|san vuon|khuon vien|dua don|don tien|bai (?:do|dau)|thang may|\bxe dap\b|khu vui choi|tien nghi|tien ich|\btour\b|cau truot|minibar'
PRICE = r'\bgia\b|\bphi\b|tien coc|phu thu|thu them|hai lan|dang tien|xung dang|mat tien|phai tra|tinh tien|doi tien|doi tra|qua dat|qua mac|re tien|gia tri|dat do|mac hon|gia tien|so tien'
INDIRECT = r'loay hoay|phai .{0,65}(?:di bo|bang qua|di vong|doi|tra them|thue|chuyen phong|tu mang|tu xach|tu tim|tu goi)|den (?:may|hai|ba|bon|5|10|15|20|30) (?:lan|phut)|kho tim|khuat|bi lac|chua ke|khong xung|khong dang|them .{0,20}(?:nghin|dong|k\b)|thang bo|khong tim|het cho|khong bat duoc|chi mo|giam gia|lai tinh|bao mien phi|co the (?:them|doi|cai thien)'
GOOD = r'\btot\b|\bdep\b|\brong\b|\bngon\b|thoai mai|hai long|\bsach\b|thich|tuyet|thuan tien|rat on|\bchill\b|da dang|nhiet tinh|phai chang|hop ly|\bre\b|dang tien|tien loi|thu vi|chuyen nghiep'
BAD = r'\bxa\b|\bon\b|\bban\b|\bte\b|\bkem\b|\bcham\b|\bdat\b|\bmac\b|\bcu\b|\bnho\b|\bhep\b|\byt\b|\bye u\b|\byeu\b|\bdo\b|khong|\bkho\b|\bhet\b|\bhong\b|\bthieu\b|that vong|bat tien|nen (?:them|sua|cai thien)'
CONTRAST = r'\bnhung\b|tuy nhien|mac du|\btuy\b|diem tru|ngoai tru|chi co|co dieu|duoc cai|bu lai|hoi tiec|diem cong'
ROOM = r'phong|giuong|may lanh|dieu hoa|cua so|nha tam|vach|thiet bi|thiet ke|bo tri|cach am|bon tam|voi sen|phong ngu'
SERVICE = r'nhan vien|le tan|bao ve|phuc vu|dich vu|check.?in|doi phong|check.?out'
FOOD = r'an sang|bua sang|buffet|do an|mon an|thuc an|nha hang|do uong|\bbar\b'
HYGIENE = r'sach se|\bsach\b|\bban\b|mui hoi|\bmui\b|\bgi an\b|\bgian\b|am moc|vet ban|\bbui\b|ve sinh'
ABBR = r'\b(?:ko|k|kh|k0|hok|dc|dk|đc|ks|nv|mn|mik|mk|vs|cx|okie|ntn|bt|vd|tks|bth|khg|đk|e|lun|rùi|nvs)\b'


def count(pattern, text):
    return len(re.findall(pattern, text))


def scores(text):
    t = plain(text)
    aspects = [LOCATION, AMENITY, PRICE, ROOM, SERVICE, FOOD, HYGIENE]
    hits = [count(p, t) for p in aspects]
    good, bad, contrast = (count(p, t) for p in (GOOD, BAD, CONTRAST))
    loc_pos, loc_neg = count(LOC_POS, t), count(LOC_NEG, t)
    clauses = re.split(r'[,.;!?]|' + CONTRAST, t)
    shared = 0
    for pattern in aspects:
        positive = any(re.search(pattern, c) and re.search(GOOD, c) for c in clauses)
        negative = any(re.search(pattern, c) and re.search(BAD, c) for c in clauses)
        if positive and negative:
            shared += 1
    aa = count(ABBR, text.lower())
    accent = len(re.findall(r'[^\x00-\x7f]', re.sub(r'[^\w]', '', text)))
    mix = (4 * min(loc_pos, loc_neg) + 3 * shared + min(hits[0]+hits[1], 3)
           + 2 * bool(contrast) + bool(good) + bool(bad)) if good and bad else 0
    scope = (4 * count(r'vi tri (?:dat|cua|phong)|(?:view|tam nhin) .{0,18}phong|#{1,2}|ho boi.{0,30}(?:do|ban|mui)|nhac.{0,35}doi dien|cach am|phu thu|quanh khach san|cho do xe|bai do xe|bai dau xe|cho dau xe|quan an (?:ben|gan|xung)|thang may|wifi|wi fi|doi dien.{0,30}\bon\b', t)
             + 2 * bool(hits[0] and hits[3]) + 2 * bool(hits[1] and hits[3])
             + 2 * bool(hits[0] and hits[5]))
    indirect = 5 * count(INDIRECT, t) + min(hits[0]+hits[1]+hits[2], 4)
    interference = (2 * sum(bool(h) for h in hits) + 3 * bool(contrast)
                    + 3 * bool(hits[0] or hits[2] or hits[1])
                    - 2 * shared) if good and bad and sum(bool(h) for h in hits) >= 2 else 0
    writing = (5 * min(aa, 4) + 18 * (accent == 0) + min(sum(hits), 5)
               if aa or accent == 0 else 0)
    return [mix, scope, indirect, interference, writing]


def prepare():
    WORK.mkdir(exist_ok=True)
    protected = [DATA / 'train.csv', DATA / 'test_blind.csv']
    protected_sha = {p.name: digest(p) for p in protected}
    excluded = DuplicateFilter()
    # Với tập chấm, chỉ tính dấu vân tay trong tiến trình cục bộ để loại trùng.
    # Không xuất câu, ID, điểm tương đồng từng dòng hay cặp trùng của tập chấm.
    for path in protected:
        for r in rows(path):
            excluded.add(signature(r['text']))
    out = []
    seen = DuplicateFilter()
    n_skipped = 0
    rng = random.Random(42)
    for line, r in enumerate(rows(SOURCE), 2):
        raw = clean(r['review'], '')
        review = clean(r['review'], r['hotel_name'])
        n = len(review.split())
        if not 9 <= n <= 69 or len(review) > 455:
            continue
        relevance = scores(review)
        if max(relevance) < 4:
            continue
        key = signature(review)
        if excluded.matches(signature(raw)) or excluded.matches(key):
            n_skipped += 1
            continue
        if seen.matches(key):
            continue
        seen.add(key)
        # Hạn chế danh sách ứng viên bị chi phối bởi các review dài nhiều từ khóa.
        priority = [s + rng.uniform(0, 5.0) - (0.06 * n) for s in relevance]
        out.append({'k': len(out) + 1, 'source_id': r['source_id'], 'line': line,
                    'text': review, 'n': n, 'hotel': r['hotel_name'],
                    'score': relevance, 'priority': priority})
    (WORK / 'candidates.json').write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    stats = {'so_ung_vien': len(out), 'ung_vien_bi_loai_vi_trung_gan_trung': n_skipped,
             'original_sha256': protected_sha, 'source_sha256': digest(SOURCE)}
    (WORK / 'screening.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(stats)


def show(group, offset, size):
    out = json.loads((WORK / 'candidates.json').read_text(encoding='utf-8'))
    labeled_path = Path(__file__).with_name('nhan_codex.tsv')
    if labeled_path.exists():
        labeled = {int(line.split()[0]) for line in labeled_path.read_text().splitlines() if line.strip()}
        out = [r for r in out if r['k'] not in labeled]
    if group == 5:
        out = [r for r in out if r['score'][4] >= 10]
    def priority(r):
        value = r['priority'][group - 1]
        original = r['text'].lower()
        t = plain(original)
        mode = sys.argv[4] if len(sys.argv) > 4 else ''
        if group == 1:
            c = bool(re.search(CONTRAST, t))
            neg = bool(re.search(r'\b(?:xa(?: qua| trung| bien| khu| pho| san|\b)|kho tim|bat tien|nho|hep|nong|cham|yeu|hong|dat do|qua dat|qua mac|kem|do|ban|khong (?:co|tot|gan|duoc|the)|thieu|phai |hoi [a-z]+)', t))
            # Phân biệt "ồn" với "ổn" trong bước ưu tiên đọc.
            neg |= 'ồn' in r['text'].lower()
            value = value * .4 + 9 * neg + 7 * c
            if re.search(LOC_POS, t) and re.search(LOCATION, t):
                value += 8 * bool(re.search(r'\bxa\b|kho tim|bat tien|hem.{0,14}(?:nho|hep)|duong.{0,14}(?:hep|nho)|khuat|phai (?:di bo|bang qua|di vong)', t) or 'ồn' in r['text'].lower())
            if re.search(AMENITY, t) and c and neg:
                value += 5
            # Ưu tiên cặp bằng chứng mạnh, có cảm xúc đối lập ở cùng khía cạnh.
            loc_bad = r'xa (?:trung tam|bien|pho co|thi tran|san bay|khu|qua)|(?:hem|ngo|duong vao).{0,18}(?:hep|nho|kho)|vi tri.{0,20}(?:bat tien|khong thuan|kho tim)|khong gan|khong sat|phai (?:di bo|bang qua|di vong)|hoi xa|xac xoi'
            patterns = [
                (r'gan (?:bien|trung tam|pho co|cho|san bay)|sat bien|doi dien bien|vi tri (?:dep|tot|thuan)|khu vuc yen tinh|di lai (?:de|thuan|tien)', loc_bad),
                (r'(?:' + AMENITY + r').{0,35}(?:dep|tot|rong|moi|nhanh|thuan tien|thoai mai|mien phi)', r'(?:' + AMENITY + r').{0,38}(?:nho|yeu|cham|hong|dong cua|qua it|khong|bat tien|dong qua)'),
                (r'(?:' + ROOM + r').{0,28}(?:rong|dep|moi|em|thoai mai|thoang)', r'(?:' + ROOM + r').{0,28}(?:nho|hep|nong|hong|cu|kem|khong co|bi thieu)|cach am.{0,12}kem'),
                (r'(?:' + FOOD + r').{0,24}(?:ngon|da dang|phong phu|hap dan)', r'(?:' + FOOD + r').{0,24}(?:hoi it|khong ngon|khong da dang|don dieu|binh thuong|tam duoc|khong hop)'),
                (r'(?:' + SERVICE + r').{0,24}(?:than thien|nhiet tinh|tan tinh|vui ve|chu dao|lich su|niem no)', r'(?:' + SERVICE + r').{0,28}(?:cham|kem|khong nhiet|kho chiu|khong than|tho o|tho lo|can cai thien)'),
                (r'dang tien|dang dong tien|gia.{0,18}(?:phai chang|hop ly)|xung dang', r'qua dat|qua mac|gia.{0,18}(?:hoi cao|qua cao|hoi dat)|khong xung')]
            for i, (positive, negative) in enumerate(patterns):
                if re.search(positive, t) and re.search(negative, t):
                    value += 22 if i < 2 else 10
            if mode == 'contrast':
                value = value * 0.23
                value += 12 * bool(re.search(r'\b(?:nhưng|tuy nhiên|mặc dù|bù lại|điểm trừ|duy nhất|có điều|hơi tiếc)\b', r['text'].lower()))
                value += 12 * bool(re.search(r'\b(?:ồn ào|hơi ồn|hơi xa|quá xa|khá xa|cũ kỹ|hơi cũ|hơi nhỏ|chật|yếu|hỏng|chậm|nghèo nàn|quá ít|hơi ít|không ngon|không gần|chưa tốt|cách âm kém|hơi đắt|quá đắt|bất tiện|khó tìm)\b', r['text'].lower()))
                value += 4 * bool(re.search(r'\b(?:hẹp|thất vọng|kém|hỏng|dơ|chưa)\b', r['text'].lower()))
                value -= 5 * bool(re.search(r'vinpearl|vinoasis|vinholiday|safari', t))
        if group == 2:
            value += 2 * bool(re.search(r'vi tri (?:dat|cua|phong)|ho boi.{0,30}(?:do|ban|mui)|cach am|bai (?:do|dau) xe|vi tri.{0,28}(?:phong|giuong|may lanh)', t))
            if mode == 'boundary':
                value = .43 * value - .18 * r['n']
                value += 12 * bool(re.search(r'vị trí (?:đặt|của phòng|phòng)|cách âm|hồ bơi.{0,26}(?:dơ|bẩn|hôi)|(?:chỗ|bãi) (?:đậu|đỗ) xe|view.{0,24}(?:bị chắn|không đẹp)|quán.{0,16}(?:đối diện|bên cạnh|gần đó)|phụ thu|tiền cọc|ồn.{0,28}(?:phòng bên|hành lang|đường)|(?:hành lang|karaoke).{0,25}ồn', original))
                value += 6 * bool(re.search(r'\b(?:hơi|không|xấu|nhỏ|chật|đắt|hẹp|ồn|kém|hỏng|bất tiện|chậm|yếu|tiếc)\b', original))
        if group == 3 and mode == 'rare':
            value = value * .22 - .14 * r['n']
            traps = [r'phụ thu|thu thêm|tính (?:thêm|tiền|phí)|thu phí|hai lần|tiền cọc|không xứng|không đáng|so với.{0,25}(?:giá|tiền)|mất .{0,20}(?:nghìn|đồng|phút)|phải trả',
                     r'khó tìm|khuất|đi lạc|băng qua|đi vòng|đi bộ xa|hẻm|không có biển|cấm xe|chạy ra|đi ra ngoài|lên xuống',
                     r'phải (?:đợi|chờ|tự|đi bộ|xách)|hết chỗ|chỉ có (?:một|1)|không (?:dám|xài|sử dụng|bắt được)|kiếm.{0,12}không|đóng cửa|khó dùng',
                     r'lớp (?:học|làm)|cắm trại|bắn cung|chèo|thuyền|chơi bida|cho mượn|chiếu phim|đón trễ|chạy theo giờ|đạp xe']
            value += 13 * sum(bool(re.search(pattern, original)) for pattern in traps)
            value += 3 * bool(re.search(r'\b(?:hơi|không|tệ|chật|cũ|đắt|chậm|bất tiện|yếu|hỏng|tiếc)\b', original))
        if group == 5:
            value -= .19 * r['n']
        return value
    ordered = sorted(out, key=lambda r: -priority(r))
    for r in ordered[offset:offset + size]:
        print(r['k'], r['text'])


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 1:
        prepare()
    else:
        show(*map(int, sys.argv[1:4]))
